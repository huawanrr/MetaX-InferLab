#!/usr/bin/env bash
# Baseline first. Each arm completes every formal wave before observer attachment.
set -Eeuo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
[[ $# == 2 ]] || { echo "usage: $0 NEW_DIRECTORY SAMPLES_JSON" >&2; exit 2; }
samples=$2
export MACA_PATH=${MACA_PATH:-/opt/maca}
export MACA_CLANG_PATH=${MACA_CLANG_PATH:-"$MACA_PATH/mxgpu_llvm/bin"}
export PATH="/opt/conda/bin:$MACA_CLANG_PATH:$MACA_PATH/bin:$MACA_PATH/ompi/bin:$MACA_PATH/ucx/bin:/opt/mxdriver/bin:$PATH"
export LD_LIBRARY_PATH="$MACA_PATH/lib:$MACA_PATH/ompi/lib:$MACA_PATH/ucx/lib:/opt/mxdriver/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="/opt/mxdriver/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export C500_MAX_MODEL_LEN=33280 C500_MAX_NUM_SEQS=4 C500_GPU_MEM_FRACTION=0.85 C500_ENABLE_MULTIMODAL=0
export VLLM_SERVER_DEV_MODE=1 PYTHONFAULTHANDLER=1 PYTHONDONTWRITEBYTECODE=1
unset INFERLAB_ATTN_PROFILE_DIR VLLM_TORCH_PROFILER_DIR
port=${C500_MIXED_SERVING_PORT:-18433}
base="http://127.0.0.1:$port"
budget=38654705664
candidate=mixed_window_stage1_q2048
arms=(baseline "$candidate")
mkdir -- "$1"
run=$(cd "$1" && pwd)
src="$run/source"
code="$src/kernels/attention_prefill"
arm_dir=
failed=0
record_check() {
    local receipt=$1 status=0
    shift
    "$@" || status=$?
    printf '%s\n' "$status" > "$receipt"
    if (( status != 0 )); then failed=1; fi
}
stop_owned() {
    local closing=$arm_dir
    arm_dir=
    if [[ -n "$closing" && -f "$closing/server/server.pid" ]]; then
        python3 -B -P "$code/serving_release.py" "$closing" "$port" || return 1
        date -u +%FT%TZ > "$closing/stopped.utc"
    fi
}
finish() {
    local status=$?
    trap - EXIT
    stop_owned || status=1
    date -u +%FT%TZ > "$run/completed.utc"
    printf '%s\n' "$status" > "$run/status"
    exit "$status"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
date -u +%FT%TZ > "$run/start.utc"
printf '%s\n' "${arms[@]}" > "$run/arm-order.txt"
printf '%s\n' "$candidate" > "$run/candidate.txt"
printf 'C500_MIXED_SERVING_PORT=%q bash %q %q %q\n' "$port" "$here/run_mixed_serving.sh" "$run" "$samples" > "$run/command.sh"
git -C "$repo" rev-parse HEAD > "$run/source-commit.txt"
git -C "$repo" status --porcelain > "$run/source-status.txt"
test ! -s "$run/source-status.txt"
files=(kernels/attention_prefill/{run_mixed_serving.sh,mixed_serving.py,mixed_prepare.py,concurrency_probe.py,concurrency_worker.py,concurrency_quality.py,window_serving.py,window_prepare.py,prepare.py,serving_compare.py,serving_worker.py,serving_release.py,check_fixed_kv.py,quality_observer.py,long_quality.py}
       scripts/{start_vllm.sh,vllm_process.py,c500_triton_attention/sitecustomize.py}
       benchmarks/serving/scheduler_probe.py benchmarks/kv_cache/{quality.py,quality-cases.json,corpus/prepare.py}
       tools/topology/verify_models.py configs/models/verified-files.json)
mkdir "$src"
(cd "$repo" && cp --parents "${files[@]}" "$src")
(cd "$src" && sha256sum "${files[@]}") > "$run/source.sha256"
cp -- "$samples" "$run/long-quality-samples.json"
(cd "$run" && printf '%s  long-quality-samples.json\n' 8ad6db032c283af7a341cfbe6edfa7907c0c1d379a1d9ef8e1a8b3f1440a11a7 | sha256sum -c -) > "$run/long-quality-samples.check"
python3 -B -P "$src/tools/topology/verify_models.py" /data/models > "$run/model-quick-check.txt"
python3 -B -P "$code/mixed_prepare.py" --output "$run/modules" > "$run/prepare.log"
export C500_PYTHON_DEPS="$code"
config='{"mode":3,"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,2,4],"max_cudagraph_capture_size":4}'
for arm in "${arms[@]}"; do
    arm_dir="$run/$arm"
    mkdir -p "$arm_dir/provenance"
    mx-smi --show-process > "$arm_dir/before-process.txt"
    grep -q 'no process found' "$arm_dir/before-process.txt"
    export C500_ATTENTION_OVERRIDE_DIR="$run/modules/$arm" INFERLAB_ATTN_STARTUP_DIR="$arm_dir/provenance"
    INFERLAB_EXPECTED_ATTENTION_SHA256=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["modules"][sys.argv[2]])' "$run/modules/manifest.json" "$arm")
    export INFERLAB_EXPECTED_ATTENTION_SHA256
    date -u +%FT%TZ > "$arm_dir/start.utc"
    bash "$src/scripts/start_vllm.sh" "$arm_dir/server" 0,1,2,3 "$port" /data/models/gemma-4-31B-it gemma-4-31B-it 4 \
        --compilation-config "$config" --attention-backend TRITON_ATTN --max-num-batched-tokens 2048 \
        --kv-cache-memory-bytes "$budget" --enable-chunked-prefill --enable-prefix-caching --worker-cls concurrency_worker.ConcurrencyWorker
    deadline=$((SECONDS+900))
    until curl -fsS --max-time 3 "$base/health" >/dev/null 2>&1; do
        state=$(ps -o stat= -p "$(cat "$arm_dir/server/server.pid")" | tr -d ' ') || true
        [[ -n $state && $state != Z* && $SECONDS -lt $deadline ]] || exit 1
        sleep 2
    done
    date -u +%FT%TZ > "$arm_dir/ready.utc"
    python3 -B -P "$code/check_fixed_kv.py" --base "$base" --out "$arm_dir/kv-before" --bytes "$budget"
    python3 -B -P "$code/mixed_serving.py" preflight --base "$base" --root "$run" --arm "$arm"
    python3 -B -P "$code/mixed_serving.py" run --base "$base" --root "$run" --arm "$arm" > "$arm_dir/performance.log" 2>&1
    date -u +%FT%TZ > "$arm_dir/performance-finished.utc"
    record_check "$arm_dir/fixed-quality.status" python3 -B -P "$src/benchmarks/kv_cache/quality.py" run \
        --endpoint "$base" --model gemma-4-31B-it --output-dir "$arm_dir/quality" > "$arm_dir/quality.log" 2>&1
    date -u +%FT%TZ > "$arm_dir/fixed-quality-finished.utc"
    record_check "$arm_dir/concurrent-natural.status" python3 -B -P "$code/concurrency_quality.py" run \
        --base-url "$base" --samples "$run/long-quality-samples.json" \
        --manifest "$run/modules/manifest.json" --provenance "$arm_dir/provenance" --arm "$arm" \
        --output-dir "$arm_dir/concurrent-natural" > "$arm_dir/concurrent-natural.log" 2>&1
    python3 -B -P "$code/check_fixed_kv.py" --base "$base" --out "$arm_dir/kv-after" --bytes "$budget"
    stop_owned
done
python3 -B -P "$code/check_fixed_kv.py" compare --snapshots "$run/baseline/kv-before" "$run/baseline/kv-after" \
    "$run/$candidate/kv-before" "$run/$candidate/kv-after" --out "$run/kv-pair.json" --bytes "$budget"
record_check "$run/performance-compare.status" python3 -B -P "$code/mixed_serving.py" compare --root "$run"
record_check "$run/quality-compare.status" python3 -B -P "$src/benchmarks/kv_cache/quality.py" compare \
    --baseline "$run/baseline/quality" --candidate "$run/$candidate/quality" --output "$run/quality-compare.json"
record_check "$run/concurrent-natural-compare.status" python3 -B -P "$code/concurrency_quality.py" compare \
    --baseline "$run/baseline/concurrent-natural" \
    --candidate "$run/$candidate/concurrent-natural" --output "$run/concurrent-natural-comparison.json"
exit "$failed"
