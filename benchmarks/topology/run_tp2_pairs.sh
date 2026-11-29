#!/usr/bin/env bash
# Exclusive four-card experiment; each service uses only the selected pair.
set -Eeuo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
attention="$repo/kernels/attention_prefill"
run=${1:?provide a new output directory}
port=${C500_TP2_PORT:-18425}
base="http://127.0.0.1:$port"
export MACA_PATH=${MACA_PATH:-/opt/maca}
export MACA_CLANG_PATH=${MACA_CLANG_PATH:-"$MACA_PATH/mxgpu_llvm/bin"}
export PATH="/opt/conda/bin:$MACA_CLANG_PATH:$MACA_PATH/ompi/bin:$MACA_PATH/ucx/bin:/opt/mxdriver/bin:$PATH"
export LD_LIBRARY_PATH="$MACA_PATH/lib:$MACA_PATH/ompi/lib:$MACA_PATH/ucx/lib:/opt/mxdriver/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="/opt/mxdriver/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export C500_MAX_MODEL_LEN=8448 C500_MAX_NUM_SEQS=4 C500_GPU_MEM_FRACTION=0.85
export C500_ENABLE_MULTIMODAL=0 C500_PYTHON_DEPS="$attention"
export INFERLAB_EXPECTED_ATTENTION_SHA256=940912ee3e65cdd6efd72b327e8be7ffc397eb6bf0db3e8bb78d82d8703d0fb6
unset INFERLAB_ATTN_PROFILE_DIR VLLM_TORCH_PROFILER_DIR VLLM_SERVER_DEV_MODE
mkdir "$run"
run=$(cd "$run" && pwd)
run_id=$(basename "$(dirname "$run")")
arm_dir=
stop_owned() {
    local closing_arm=$arm_dir
    arm_dir=
    if [[ -n "$closing_arm" && -f "$closing_arm/server/server.pid" ]]; then
        python3 -P "$attention/serving_release.py" "$closing_arm" "$port" || return 1
        date -u +%FT%TZ > "$closing_arm/stopped.utc"
    fi
}
finish() {
    status=$?
    trap - EXIT
    stop_owned || status=1
    date -u +%FT%TZ > "$run/completed.utc"
    echo "$status" > "$run/status"
    exit "$status"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf '%s\n' 01 03 21 23 > "$run/pair-order.txt"
printf '%s\n' "$run_id" > "$run/run-id.txt"
git -C "$repo" rev-parse HEAD > "$run/source-commit.txt"
git -C "$repo" status --porcelain > "$run/source-status.txt"
test ! -s "$run/source-status.txt"
mkdir "$run/source"
for source in benchmarks/topology/run_tp2_pairs.sh benchmarks/topology/tp2_client.py benchmarks/topology/tp2_observe.py benchmarks/communication/collective_probe.py kernels/attention_prefill/serving_compare.py kernels/attention_prefill/serving_worker.py kernels/attention_prefill/serving_release.py kernels/attention_prefill/prepare.py benchmarks/serving/scheduler_probe.py benchmarks/kv_cache/quality.py benchmarks/kv_cache/quality-cases.json scripts/start_vllm.sh scripts/stop_vllm.sh scripts/vllm_process.py scripts/c500_triton_attention/sitecustomize.py tools/topology/verify_models.py configs/models/verified-files.json; do
    mkdir -p "$run/source/$(dirname "$source")"
    cp "$repo/$source" "$run/source/$source"
done
find "$run/source" -type f -exec sha256sum {} + > "$run/source.sha256"
python3 -P "$repo/tools/topology/verify_models.py" /data/models > "$run/model-quick-check.txt"
python3 -P "$attention/prepare.py" --candidate tile32 --output "$run/modules" > "$run/prepare.log"
# Only the identical compatibility module is used. The generated tile32 arm is unused.
export C500_ATTENTION_OVERRIDE_DIR="$run/modules/baseline"
python3 - "$run" <<'PY'
import json, os, pathlib, sys
out = pathlib.Path(sys.argv[1])
record = {"policy": "inherited CPU and memory affinity; no explicit NUMA binding",
          "driver_cpus": sorted(os.sched_getaffinity(0)),
          "status": pathlib.Path('/proc/self/status').read_text(),
          "cpuset": {}}
for name in ('cpuset.cpus.effective', 'cpuset.mems.effective'):
    path = pathlib.Path('/sys/fs/cgroup') / name
    record['cpuset'][name] = path.read_text() if path.exists() else None
(out / 'host-policy.json').write_text(json.dumps(record, indent=2))
PY
mx-smi topo -m > "$run/topology.txt"
# Isolated two-rank communication is measured separately from model timings.
# Group ranks 0,1 map to the selected physical pair, including the directed 2,1 arm.
mkdir "$run/collectives"
for pair in 01 03 21 23; do
    devices="${pair:0:1},${pair:1:1}"
    mx-smi --show-process > "$run/collectives/$pair-before-process.txt"
    grep -q 'no process found' "$run/collectives/$pair-before-process.txt"
    echo "$(date -u +%FT%TZ) collective pair=$pair"
    collective_status=0
    CUDA_VISIBLE_DEVICES="$devices" timeout --kill-after=10s 240 torchrun --standalone --nproc-per-node=2 \
        "$repo/benchmarks/communication/collective_probe.py" \
        --output "$run/collectives/$pair.json" --groups 0,1 --dtype bfloat16 \
        --sizes-kib 11 256 5376 21504 --ops all_reduce --rounds 3 --warmups 5 --samples 20 \
        > "$run/collectives/$pair.log" 2>&1 || collective_status=$?
    printf '%s\n' "$collective_status" > "$run/collectives/$pair.status"
    deadline=$((SECONDS+35))
    while true; do
        timeout --kill-after=1s 3 mx-smi --show-process > "$run/collectives/$pair-after-process.txt" || true
        grep -q 'no process found' "$run/collectives/$pair-after-process.txt" && break
        [[ $SECONDS -lt $deadline ]] || break
        sleep 1
    done
    [[ $collective_status == 0 ]]
    grep -q 'no process found' "$run/collectives/$pair-after-process.txt"
done
flags=(--compilation-config '{"mode":3,"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,2,4],"max_cudagraph_capture_size":4}'
       --attention-backend TRITON_ATTN --max-num-batched-tokens 2048
       --enable-chunked-prefill --enable-prefix-caching --worker-cls serving_worker.ServingWorker)
for pair in 01 03 21 23; do
    devices="${pair:0:1},${pair:1:1}"
    arm_dir="$run/$pair"
    mkdir "$arm_dir" "$arm_dir/provenance"
    mx-smi --show-process > "$arm_dir/before-process.txt"
    grep -q 'no process found' "$arm_dir/before-process.txt"
    export INFERLAB_ATTN_STARTUP_DIR="$arm_dir/provenance"
    echo "$(date -u +%FT%TZ) starting pair=$pair"
    date -u +%FT%TZ > "$arm_dir/start.utc"
    bash "$repo/scripts/start_vllm.sh" "$arm_dir/server" "$devices" "$port" \
        /data/models/gemma-4-31B-it gemma-4-31B-it 2 "${flags[@]}"
    deadline=$((SECONDS+900))
    until curl -fsS --max-time 3 "$base/health" >/dev/null 2>&1; do
        state=$(ps -o stat= -p "$(cat "$arm_dir/server/server.pid")" | tr -d ' ') || true
        [[ -n "$state" && "$state" != Z* && $SECONDS -lt $deadline ]] || exit 1
        sleep 2
    done
    date -u +%FT%TZ > "$arm_dir/ready.utc"
    python3 -P "$here/tp2_observe.py" --run-dir "$arm_dir" --devices "$devices" \
        --out "$arm_dir/observation-before.json" --expected-sha "$INFERLAB_EXPECTED_ATTENTION_SHA256"
    echo "$(date -u +%FT%TZ) timing pair=$pair"
    python3 -P "$here/tp2_client.py" --base-url "$base" --out "$arm_dir/client" --pair "$pair" --run-id "$run_id" \
        > "$arm_dir/performance.log" 2>&1
    date -u +%FT%TZ > "$arm_dir/performance-finished.utc"
    python3 -P "$here/tp2_observe.py" --run-dir "$arm_dir" --devices "$devices" \
        --out "$arm_dir/observation-after.json" --expected-sha "$INFERLAB_EXPECTED_ATTENTION_SHA256"
    python3 -P "$repo/benchmarks/kv_cache/quality.py" run --endpoint "$base" --model gemma-4-31B-it \
        --output-dir "$arm_dir/quality" > "$arm_dir/quality.log" 2>&1
    stop_owned
done
python3 -P "$here/tp2_client.py" compare --run-id "$run_id" \
    --arms "$run/01/client" "$run/03/client" "$run/21/client" "$run/23/client" --out "$run/comparison.json"
for pair in 03 21 23; do
    python3 -P "$repo/benchmarks/kv_cache/quality.py" compare --baseline "$run/01/quality" \
        --candidate "$run/$pair/quality" --output "$run/quality-01-$pair.json"
done
