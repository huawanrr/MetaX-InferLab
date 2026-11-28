#!/usr/bin/env bash
set -Eeuo pipefail

phase=$1
scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
model=/data/models/gemma-4-26B-A4B-it
served=gemma-4-26B-A4B-it
export C500_ATTENTION_OVERRIDE_DIR="$scripts/c500_triton_attention"
export C500_BENCH_INPUTS=512 C500_BENCH_CONCURRENCIES=4

run_case() (
  local label=$1
  shift
  local run="$phase/$label"
  bash "$scripts/start_vllm.sh" "$run" 0,1,2,3 8000 "$model" "$served" 4 \
    --attention-backend TRITON_ATTN "$@"
  trap 'bash "$scripts/stop_vllm.sh" "$run"' EXIT
  setsid bash "$scripts/sample_gpu.sh" "$run" >"$run/gpu.log" 2>&1 </dev/null &
  echo "$!" >"$run/sampler.pid"
  setsid bash "$scripts/bench_serving.sh" "$run" 8000 "$model" "$served" >"$run/bench.log" 2>&1 </dev/null &
  local bench=$!
  echo "$bench" >"$run/bench.pid"
  local status=0
  wait "$bench" || status=$?
  echo "$status" >"$run/bench.status"
  python3 "$scripts/summarize_bench.py" "$run" >"$run/metrics.json"
  echo "$(date -Is) $label benchmark status=$status"
  return "$status"
)

run_case 20261128_26b_tp4
run_case 20261128_26b_tp4_ep4 --enable-expert-parallel
date -Is >"$phase/moe.done"
