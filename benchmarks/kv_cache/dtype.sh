#!/usr/bin/env bash
# Start both arms with identical service settings and separate run directories.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
action=${1:?action: start, performance, quality, stop or all}
out=${2:?provide a new experiment directory}
arm=${3:-}
mkdir -p "$out"
out=$(cd "$out" && pwd)
if [[ $action == all ]]; then
  for mode in bf16 fp8; do
    (
      bash "$0" start "$out" "$mode"
      trap 'bash "$0" stop "$out" "$mode"' EXIT
      bash "$0" performance "$out" "$mode"
      bash "$0" quality "$out" "$mode"
    )
  done
  python3 "$here/quality.py" compare --baseline "$out/bf16/quality" --candidate "$out/fp8/quality" --output "$out/quality-comparison.json"
  exit 0
fi
case "$arm" in
  bf16) cache=bfloat16 ;;
  fp8) cache=fp8_e4m3 ;;
  *) echo "Choose bf16 or fp8" >&2; exit 2 ;;
esac
run="$out/$arm"
if [[ $action == start ]]; then
  mkdir "$run"
  mkdir "$run/worker"
  port=${C500_KV_PORT:-18326}
  model=${C500_KV_MODEL:-/data/models/gemma-4-26B-A4B-it}
  gpus=${C500_KV_GPUS:-0,1}
  printf '%s\n' "$port" > "$run/port"
  printf '%s\n' "${model##*/}" > "$run/served-model"
  export C500_KV_DTYPE_AUDIT="$run/worker"
  export C500_PYTHON_DEPS="$here"
  export C500_ATTENTION_OVERRIDE_DIR="$repo/scripts/c500_triton_attention"
  export C500_MAX_MODEL_LEN=4096 C500_MAX_NUM_SEQS=4 C500_GPU_MEM_FRACTION=0.85
  date -u +%FT%TZ > "$run/start.utc"
  bash "$repo/scripts/start_vllm.sh" "$run/server" "$gpus" "$port" "$model" "${model##*/}" 2 \
    --attention-backend TRITON_ATTN --kv-cache-dtype "$cache" --worker-cls kv_dtype_worker.CacheAuditWorker \
    --no-enable-prefix-caching --enable-chunked-prefill --max-num-batched-tokens 2048 --enforce-eager
  trap 'bash "$repo/scripts/stop_vllm.sh" "$run/server"' EXIT
  if ! (
    pid=$(cat "$run/server/server.pid")
    deadline=$((SECONDS + 720))
    until curl -fsS --max-time 3 "http://127.0.0.1:$port/health" >/dev/null 2>&1; do
      state=$(ps -o stat= -p "$pid" | tr -d ' ') || true
      [[ -n $state && $state != Z* && $SECONDS -lt $deadline ]] || exit 1
      sleep 2
    done
    [[ -s "$run/worker/rank-0.json" && -s "$run/worker/rank-1.json" ]]
  ); then
    echo "$arm readiness failed; see the server logs" >&2
    exit 1
  fi
  date -u +%FT%TZ > "$run/ready.utc"
  curl -fsS "http://127.0.0.1:$port/metrics" | awk '/^vllm:cache_config_info\{/' > "$run/cache-config.prom"
  trap - EXIT
  exit 0
fi
port=$(cat "$run/port")
model=$(cat "$run/served-model")
base="http://127.0.0.1:$port"
case "$action" in
  performance)
    (set -C; date -u +%FT%TZ > "$run/performance-start.utc")
    python3 "$here/client.py" --base "$base" --model "$model" --output "$run/performance"
    date -u +%FT%TZ > "$run/performance-end.utc" ;;
  quality)
    (set -C; date -u +%FT%TZ > "$run/quality-start.utc")
    python3 "$here/quality.py" run --endpoint "$base" --model "$model" --output-dir "$run/quality"
    date -u +%FT%TZ > "$run/quality-end.utc" ;;
  stop)
    bash "$repo/scripts/stop_vllm.sh" "$run/server"
    [[ -e "$run/stopped.utc" ]] || date -u +%FT%TZ > "$run/stopped.utc" ;;
  *) echo "Unrecognized action: $action" >&2; exit 2 ;;
esac
