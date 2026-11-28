#!/usr/bin/env bash
# Launch and measure one BF16 Gemma 4 31B configuration on idle cards.
set -Eeuo pipefail

run=$1
devices=$2
tp=$3
pp=$4
port=$5
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
helpers=${C500_LAUNCH_SCRIPTS:-$here/../../scripts}
model_dir=${C500_DENSE_MODEL:-/data/models/gemma-4-31B-it}
name=gemma-4-31B-it
export C500_ATTENTION_OVERRIDE_DIR=${C500_ATTENTION_OVERRIDE_DIR:-$helpers/c500_triton_attention}

extra_args=()
if [[ ${C500_TRACE_PP:-0} == 1 ]]; then
    trace_config=$(python3 -c 'import json,os,sys; print(json.dumps({"profiler":"torch","torch_profiler_dir":os.path.abspath(sys.argv[1]),"ignore_frontend":True,"torch_profiler_with_stack":False,"torch_profiler_dump_cuda_time_total":False}))' "$run/trace")
    extra_args+=(--profiler-config "$trace_config")
fi
bash "$helpers/start_vllm.sh" "$run" "$devices" "$port" "$model_dir" "$name" "$tp" \
    --pipeline-parallel-size "$pp" --attention-backend TRITON_ATTN --enforce-eager "${extra_args[@]}"
trap 'bash "$helpers/stop_vllm.sh" "$run"' EXIT
pid=$(cat "$run/server.pid")
deadline=$((SECONDS + 900))
until curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; do
    if [[ $SECONDS -ge $deadline || ! $(ps -o stat= -p "$pid") =~ ^[^Z[:space:]] ]]; then
        echo "Service failed to become ready" >&2
        exit 1
    fi
    sleep 3
done
date -Is > "$run/ready.txt"
bash "$here/measure_pp.sh" "$run" "$port" "$name"
if [[ ${C500_TRACE_PP:-0} == 1 ]]; then
    # Start profiling only after the uninstrumented 512:32 measurements.
    curl -fsS -X POST --max-time 90 "http://127.0.0.1:$port/start_profile"
    curl -fsS --max-time 90 "http://127.0.0.1:$port/v1/completions" \
        -H 'Content-Type: application/json' \
        -d '{"model":"gemma-4-31B-it","prompt":[17,18,19,20,21,22,23,24],"max_tokens":3,"temperature":0,"ignore_eos":true}' \
        > "$run/profile-request.json"
    curl -fsS -X POST --max-time 180 "http://127.0.0.1:$port/stop_profile"
fi
