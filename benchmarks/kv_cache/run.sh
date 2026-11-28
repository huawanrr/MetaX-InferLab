#!/usr/bin/env bash
set -euo pipefail

# Usage: bash benchmarks/kv_cache/run.sh NEW_RUN_DIR [baseline|no_prefix|small_chunk|eager ...]
root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
baseline="$root/../../scripts"
if [[ ! -f "$baseline/start_vllm.sh" ]]; then baseline=/data/C500-MoE-PDServe/scripts; fi
baseline=${C500_BASELINE_SCRIPTS:-"$baseline"}
model=${C500_KV_MODEL:-/data/models/gemma-4-26B-A4B-it}
served=${model##*/}
gpus=${C500_KV_GPUS:-2,3}
tp=${C500_KV_TP:-2}
port=${C500_KV_PORT:-18322}
directory=${1:?provide a new run directory}
shift
cases=("$@")
if (( ${#cases[@]} == 0 )); then cases=(baseline no_prefix small_chunk eager); fi
mkdir -p "$directory"
directory=$(cd "$directory" && pwd)
export C500_ATTENTION_OVERRIDE_DIR="$baseline/c500_triton_attention"
export C500_MAX_MODEL_LEN=4096 C500_MAX_NUM_SEQS=4 C500_GPU_MEM_FRACTION=0.85
export PYTHONPATH="$baseline${PYTHONPATH:+:$PYTHONPATH}"

run_case() (
  label=$1
  flags=(--enable-prefix-caching)
  tokens=2048
  case "$label" in
    baseline) ;;
    no_prefix) flags=(--no-enable-prefix-caching) ;;
    small_chunk) tokens=512 ;;
    eager) flags+=(--enforce-eager) ;;
    *) echo "Unknown case $label" >&2; return 2 ;;
  esac
  run="$directory/$label"
  mkdir "$run"
  bash "$baseline/start_vllm.sh" "$run" "$gpus" "$port" "$model" "$served" "$tp" \
    --attention-backend TRITON_ATTN --enable-chunked-prefill --max-num-batched-tokens "$tokens" "${flags[@]}"
  trap 'bash "$baseline/stop_vllm.sh" "$run"' EXIT
  pid=$(cat "$run/server.pid")
  deadline=$((SECONDS + 720))
  until curl -fsS --max-time 3 "http://127.0.0.1:$port/health" >/dev/null 2>&1; do
    state=$(ps -o stat= -p "$pid" | tr -d ' ') || true
    [[ -n $state && $state != Z* && $SECONDS -lt $deadline ]] || { echo "$label readiness failed" >&2; return 1; }
    sleep 2
  done
  date -Is >"$run/ready.txt"
  python3 "$root/client.py" --base "http://127.0.0.1:$port" --model "$served" --output "$run/workload"
)

for label in "${cases[@]}"; do
  run_case "$label"
done
