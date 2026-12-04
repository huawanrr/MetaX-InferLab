#!/usr/bin/env bash
# One accepted stage1 service: unobserved warm C4 wave, then a diagnostic observed wave.
set -Eeuo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
[[ $# == 1 ]] || { echo "usage: $0 NEW_DIRECTORY" >&2; exit 2; }
export MACA_PATH=${MACA_PATH:-/opt/maca}
export MACA_CLANG_PATH=${MACA_CLANG_PATH:-"$MACA_PATH/mxgpu_llvm/bin"}
export PATH="/opt/conda/bin:$MACA_CLANG_PATH:$MACA_PATH/bin:$MACA_PATH/ompi/bin:$MACA_PATH/ucx/bin:/opt/mxdriver/bin:$PATH"
export LD_LIBRARY_PATH="$MACA_PATH/lib:$MACA_PATH/ompi/lib:$MACA_PATH/ucx/lib:/opt/mxdriver/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="/opt/mxdriver/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export C500_MAX_MODEL_LEN=33280 C500_MAX_NUM_SEQS=4 C500_GPU_MEM_FRACTION=0.85 C500_ENABLE_MULTIMODAL=0
export VLLM_SERVER_DEV_MODE=1 PYTHONFAULTHANDLER=1 PYTHONDONTWRITEBYTECODE=1
unset INFERLAB_ATTN_PROFILE_DIR VLLM_TORCH_PROFILER_DIR
port=${C500_CONCURRENCY_PROBE_PORT:-18431}
base="http://127.0.0.1:$port"
budget=38654705664
candidate=window_stage1_q2048
mkdir -- "$1"
run=$(cd "$1" && pwd)
src="$run/source"
code="$src/kernels/attention_prefill"
arm="$run/$candidate"
finish() {
    local status=$?
    trap - EXIT
    if [[ -f "$arm/server/server.pid" ]]; then
        python3 -B -P "$code/serving_release.py" "$arm" "$port" || status=1
    fi
    date -u +%FT%TZ > "$run/completed.utc"
    printf '%s\n' "$status" > "$run/status"
    exit "$status"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
date -u +%FT%TZ > "$run/start.utc"
printf 'C500_CONCURRENCY_PROBE_PORT=%q bash %q %q\n' "$port" "$here/run_concurrency_probe.sh" "$run" > "$run/command.sh"
git -C "$repo" rev-parse HEAD > "$run/source-commit.txt"
git -C "$repo" status --porcelain > "$run/source-status.txt"
test ! -s "$run/source-status.txt"
files=(kernels/attention_prefill/{run_concurrency_probe.sh,concurrency_probe.py,concurrency_worker.py,window_serving.py,window_prepare.py,prepare.py,serving_compare.py,serving_worker.py,serving_release.py,check_fixed_kv.py,quality_observer.py}
       scripts/{start_vllm.sh,vllm_process.py,c500_triton_attention/sitecustomize.py}
       benchmarks/serving/scheduler_probe.py tools/topology/verify_models.py configs/models/verified-files.json)
mkdir "$src"
(cd "$repo" && cp --parents "${files[@]}" "$src")
(cd "$src" && sha256sum "${files[@]}") > "$run/source.sha256"
python3 -B -P "$src/tools/topology/verify_models.py" /data/models > "$run/model-quick-check.txt"
python3 -B -P "$code/window_prepare.py" --candidate "$candidate" --output "$run/modules" > "$run/prepare.log"
mkdir -p "$arm/provenance"
mx-smi --show-process > "$arm/before-process.txt"
grep -q 'no process found' "$arm/before-process.txt"
export C500_PYTHON_DEPS="$code" C500_ATTENTION_OVERRIDE_DIR="$run/modules/$candidate" INFERLAB_ATTN_STARTUP_DIR="$arm/provenance"
export INFERLAB_EXPECTED_ATTENTION_SHA256=26efa2bd6370bf968b51d69b90a5353b4fedd4df426a2b1bcb75308a5221275d
config='{"mode":3,"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,2,4],"max_cudagraph_capture_size":4}'
bash "$src/scripts/start_vllm.sh" "$arm/server" 0,1,2,3 "$port" /data/models/gemma-4-31B-it gemma-4-31B-it 4 \
    --compilation-config "$config" --attention-backend TRITON_ATTN --max-num-batched-tokens 2048 \
    --kv-cache-memory-bytes "$budget" --enable-chunked-prefill --enable-prefix-caching --worker-cls concurrency_worker.ConcurrencyWorker
deadline=$((SECONDS+900))
until curl -fsS --max-time 3 "$base/health" >/dev/null 2>&1; do
    state=$(ps -o stat= -p "$(cat "$arm/server/server.pid")" | tr -d ' ') || true
    [[ -n $state && $state != Z* && $SECONDS -lt $deadline ]] || exit 1
    sleep 2
done
date -u +%FT%TZ > "$arm/ready.utc"
python3 -B -P "$code/check_fixed_kv.py" --base "$base" --out "$arm/kv-before" --bytes "$budget"
python3 -B -P "$code/concurrency_probe.py" run --base "$base" --arm-dir "$arm" --out "$arm/requests" > "$arm/probe.log" 2>&1
python3 -B -P "$code/check_fixed_kv.py" --base "$base" --out "$arm/kv-after" --bytes "$budget"
python3 -B -P "$code/check_fixed_kv.py" compare --snapshots "$arm/kv-before" "$arm/kv-after" --out "$run/kv-pair.json" --bytes "$budget"
