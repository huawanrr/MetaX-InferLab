#!/usr/bin/env bash
# Independent device profile of the accepted W8 baseline; never a performance trial.
set -Eeuo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
run=${1:?Expected a new output directory}
export MACA_PATH=${MACA_PATH:-/opt/maca}
export MACA_CLANG_PATH=${MACA_CLANG_PATH:-"$MACA_PATH/mxgpu_llvm/bin"}
export PATH="/opt/conda/bin:$MACA_CLANG_PATH:$MACA_PATH/ompi/bin:$MACA_PATH/ucx/bin:/opt/mxdriver/bin:$PATH"
export LD_LIBRARY_PATH="$MACA_PATH/lib:$MACA_PATH/ompi/lib:$MACA_PATH/ucx/lib:/opt/mxdriver/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="/opt/mxdriver/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export C500_MAX_MODEL_LEN=33280 C500_MAX_NUM_SEQS=4 C500_GPU_MEM_FRACTION=0.85
export C500_ENABLE_MULTIMODAL=0 VLLM_SERVER_DEV_MODE=1 PYTHONFAULTHANDLER=1
unset INFERLAB_ATTN_PROFILE_DIR VLLM_TORCH_PROFILER_DIR
port=${C500_COMPILED_PROFILE_PORT:-18427}
base="http://127.0.0.1:$port"
mkdir "$run"
run=$(cd "$run" && pwd)
finish() {
    status=$?
    trap - EXIT
    if [[ -f "$run/server/server.pid" ]]; then
        python3 -P "$here/serving_release.py" "$run" "$port" || status=1
    fi
    date -u +%FT%TZ > "$run/stopped.utc"
    echo "$status" > "$run/status"
    exit "$status"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
date -u +%FT%TZ > "$run/start.utc"
git -C "$repo" rev-parse HEAD > "$run/source-commit.txt"
git -C "$repo" status --porcelain > "$run/source-status.txt"
test ! -s "$run/source-status.txt"
mx-smi --show-process > "$run/before-process.txt"
grep -q 'no process found' "$run/before-process.txt"
mkdir "$run/source" "$run/trace" "$run/provenance"
for source in kernels/attention_prefill/{run_compiled_profile.sh,capture_compiled_profile.py,compiled_profile_worker.py,compiled_profile_observer.py,compiled_profile_report.py,check_fixed_kv.py,quality_observer.py,serving_compare.py,serving_worker.py,serving_release.py,prepare.py,profile_report.py} scripts/{start_vllm.sh,stop_vllm.sh,vllm_process.py,c500_triton_attention/sitecustomize.py} benchmarks/serving/scheduler_probe.py tools/trace_analyzer/moe.py tools/topology/verify_models.py configs/models/verified-files.json; do
    mkdir -p "$run/source/$(dirname "$source")"
    cp "$repo/$source" "$run/source/$source"
done
find "$run/source" -type f -exec sha256sum {} + > "$run/source.sha256"
python3 -P "$repo/tools/topology/verify_models.py" /data/models > "$run/model-quick-check.txt"
python3 -P "$here/prepare.py" --candidate warps8_q2048 --output "$run/modules" > "$run/prepare.log"
export C500_ATTENTION_OVERRIDE_DIR="$run/modules/warps8_q2048"
export C500_PYTHON_DEPS="$here" INFERLAB_ATTN_STARTUP_DIR="$run/provenance"
export INFERLAB_EXPECTED_ATTENTION_SHA256=d3e60b5b8fdf9002e5ed6f9cdf08950b5253c5a0ae5083f7174af5a8a2e2063b
config=$(python3 -c 'import json,sys; print(json.dumps({"profiler":"torch","torch_profiler_dir":sys.argv[1],"torch_profiler_record_shapes":False,"torch_profiler_with_stack":False,"ignore_frontend":True}))' "$run/trace")
bash "$repo/scripts/start_vllm.sh" "$run/server" 0,1,2,3 "$port" /data/models/gemma-4-31B-it gemma-4-31B-it 4 \
    --compilation-config '{"mode":3,"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,2,4],"max_cudagraph_capture_size":4}' \
    --attention-backend TRITON_ATTN --max-num-batched-tokens 2048 --kv-cache-memory-bytes 38654705664 \
    --enable-chunked-prefill --enable-prefix-caching --worker-cls compiled_profile_worker.CompiledProfileWorker \
    --profiler-config "$config"
deadline=$((SECONDS+900))
until curl -fsS --max-time 3 "$base/health" >/dev/null 2>&1; do
    state=$(ps -o stat= -p "$(cat "$run/server/server.pid")" | tr -d ' ') || true
    [[ -n "$state" && "$state" != Z* && $SECONDS -lt $deadline ]] || exit 1
    sleep 2
done
date -u +%FT%TZ > "$run/ready.utc"
python3 -P "$here/check_fixed_kv.py" --base "$base" --out "$run/kv-before" --bytes 38654705664
python3 -P "$here/capture_compiled_profile.py" --base "$base" --out "$run/requests" > "$run/capture.log" 2>&1
python3 -P "$here/check_fixed_kv.py" --base "$base" --out "$run/kv-after" --bytes 38654705664
python3 -P "$here/check_fixed_kv.py" compare --snapshots "$run/kv-before" "$run/kv-after" \
    --out "$run/kv-pair.json" --bytes 38654705664
python3 -P "$here/compiled_profile_report.py" --worker "$run/profile-calls/w8-compiled-8k" --trace "$run/trace" \
    --output "$run/compiled-profile.json"
