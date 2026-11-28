#!/usr/bin/env bash
set -Eeuo pipefail
case_name=$1
run=$2
here=$(cd "$(dirname "$0")" && pwd)
scripts=${INFERLAB_SERVING_SCRIPTS:-$here/../../scripts}
export C500_ATTENTION_OVERRIDE_DIR="$scripts/c500_triton_attention"
export C500_BENCH_INPUTS=512 C500_BENCH_CONCURRENCIES=4
mkdir -p "$run"
run=$(cd "$run" && pwd)
if [[ -e "$run/start.txt" || -e "$run/command.sh" ]]; then
  echo "This output directory already contains a recorded launch: $run" >&2
  exit 1
fi
port=18326
served=gemma-4-31B-it
tp=1
flags=(--enforce-eager --attention-backend TRITON_ATTN)
case "$case_name" in
  dp2|dp4|dp4-uni|dp4-uni-serial)
    dp=${case_name#dp}
    dp=${dp%%-*}
    devices=0,1
    if [[ $dp == 4 ]]; then devices=0,1,2,3; fi
    export C500_GPU_MEM_FRACTION=0.97
    flags+=(--data-parallel-size "$dp" --data-parallel-size-local "$dp" --api-server-count 1)
    if [[ $case_name == dp4-uni* ]]; then
      flags+=(--distributed-executor-backend uni)
    fi
    if [[ $case_name == dp4-uni-serial ]]; then
      hook="$run/startup-hook"
      mkdir "$hook"
      cp "$C500_ATTENTION_OVERRIDE_DIR"/{sitecustomize.py,triton_unified_attention.py} "$hook/"
      cp "$here/serialize_dense_load.py" "$hook/"
      printf '\nimport serialize_dense_load\n' >> "$hook/sitecustomize.py"
      export C500_ATTENTION_OVERRIDE_DIR="$hook"
    fi
    ;;
  moe-hybrid|moe-ep2)
    served=gemma-4-26B-A4B-it
    devices=0,1,2,3
    tp=2
    if [[ $case_name == moe-ep2 ]]; then devices=2,3; tp=1; port=18328; fi
    export MXSHMEM_LIB_PATH=/opt/maca/lib
    export LD_LIBRARY_PATH="$MXSHMEM_LIB_PATH:${LD_LIBRARY_PATH:-}"
    mkdir -p "$run/trace"
    flags+=(--enable-expert-parallel --data-parallel-size 2 --data-parallel-size-local 2 --api-server-count 1
       --all2all-backend deepep_high_throughput
       --profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$run/trace\",\"torch_profiler_with_stack\":false,\"torch_profiler_record_shapes\":true,\"ignore_frontend\":true}")
    ;;
  *) echo "Expected dp2, dp4, dp4-uni, dp4-uni-serial, moe-ep2 or moe-hybrid" >&2; exit 2 ;;
esac
model="/data/models/$served"
bash "$scripts/start_vllm.sh" "$run" "$devices" "$port" "$model" "$served" "$tp" "${flags[@]}"
trap 'bash "$scripts/stop_vllm.sh" "$run"' EXIT
bash "$scripts/sample_gpu.sh" "$run" >"$run/gpu.log" 2>&1 &
sampler=$!
trap 'bash "$scripts/stop_vllm.sh" "$run"; wait "$sampler" || true' EXIT
if [[ $case_name == moe-ep2 ]]; then
    deadline=$((SECONDS+720))
    until curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; do
        state=$(ps -o stat= -p "$(cat "$run/server.pid")") || true
        [[ -n "$state" && "$state" != Z* && $SECONDS -lt $deadline ]] || exit 1
        sleep 3
    done
    bash "$here/measure_pp.sh" "$run" "$port" "$served" > "$run/probe.log" 2>&1
else
    bash "$scripts/bench_serving.sh" "$run" "$port" "$model" "$served" > "$run/bench.log" 2>&1
    python3 "$scripts/summarize_bench.py" "$run" > "$run/metrics.json"
fi
if [[ $case_name == moe-* ]]; then
    curl -fsS --max-time 90 -X POST "http://127.0.0.1:$port/start_profile" > "$run/start-profile.txt"
    for request in 1 2; do
        curl -fsS --max-time 90 "http://127.0.0.1:$port/v1/completions" -H 'Content-Type: application/json' \
          -d "{\"model\":\"$served\",\"prompt\":\"Testing routing on rank batch number $request. What is two plus two?\",\"temperature\":0,\"ignore_eos\":true,\"max_tokens\":2}" > "$run/trace-request-$request.json"
    done
    curl -fsS --max-time 180 -X POST "http://127.0.0.1:$port/stop_profile" > "$run/stop-profile.txt"
fi
