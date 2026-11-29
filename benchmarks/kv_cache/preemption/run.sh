#!/usr/bin/env bash
set -Eeuo pipefail
here=$(cd "$(dirname "$0")" && pwd)
scripts=${C500_BASELINE_SCRIPTS:-"$(cd "$here/../../../scripts" && pwd)"}
run=$(realpath -m "${1:?Pass a fresh experiment directory}")
case_name=${2:?Use pressure, control or pressure-fp8}
flags=()
case "$case_name" in
  pressure) pool=$((64 * 1024 * 1024));;
  control) pool=$((256 * 1024 * 1024));;
  pressure-fp8) pool=$((64 * 1024 * 1024)); flags+=(--kv-cache-dtype fp8_e4m3);;
  *) exit 2;;
esac
mkdir -p "$run"
dir="$run/$case_name"
mkdir "$dir"
gpus=${C500_PREEMPT_GPUS:-2,3}
port=${C500_PREEMPT_PORT:-18339}
model=${C500_KV_MODEL:-/data/models/gemma-4-26B-A4B-it}
export C500_MAX_MODEL_LEN=256 C500_MAX_NUM_SEQS=4 C500_GPU_MEM_FRACTION=0.85
export C500_PYTHON_DEPS="$here"
export C500_ATTENTION_OVERRIDE_DIR=${C500_ATTENTION_OVERRIDE_DIR:-"$scripts/c500_triton_attention"}
export INFERLAB_SCHEDULE_EVENTS="$dir/scheduler.jsonl"
bash "$scripts/start_vllm.sh" "$dir" "$gpus" "$port" "$model" "${model##*/}" 2 \
  --enforce-eager --attention-backend TRITON_ATTN --enable-chunked-prefill \
  --no-enable-prefix-caching --no-async-scheduling --max-num-batched-tokens 512 \
  --scheduler-cls observed_scheduler.ObservedScheduler --kv-cache-memory-bytes "$pool" "${flags[@]}"
trap 'bash "$scripts/stop_vllm.sh" "$dir"' EXIT
deadline=$((SECONDS+600))
until curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; do
  state=$(ps -o stat= -p "$(cat "$dir/server.pid")" | tr -d ' ') || true
  [[ -n $state && $state != Z* && $SECONDS -lt $deadline ]] || exit 1
  sleep 2
done
python "$here/client.py" "$dir" "$model" "$port"
python "$here/capture.py" "$dir" > "$dir/environment.json"
