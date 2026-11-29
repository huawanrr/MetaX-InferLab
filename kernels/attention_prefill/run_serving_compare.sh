#!/usr/bin/env bash
# Launch only after the four C500 devices are available. Each arm owns its run directory.
set -Eeuo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
run=${1:?provide a new A/B output directory}
execution=${2:-eager}
candidate=${3:-tile32}
[[ $candidate == tile32 || $candidate == blockm32 || $candidate == blockm32_q2048 ]] || { echo 'Expected candidate: tile32, blockm32 or blockm32_q2048' >&2; exit 2; }
case "$execution" in
    eager) execution_flags=(--enforce-eager) ;;
    compiled) execution_flags=(--compilation-config '{"mode":3,"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,2,4],"max_cudagraph_capture_size":4}') ;;
    *) echo 'Expected execution mode: eager or compiled' >&2; exit 2 ;;
esac
port=${C500_ATTN_SERVING_PORT:-18423}
base="http://127.0.0.1:$port"
export MACA_PATH=${MACA_PATH:-/opt/maca}
export MACA_CLANG_PATH=${MACA_CLANG_PATH:-"$MACA_PATH/mxgpu_llvm/bin"}
export PATH="/opt/conda/bin:$MACA_CLANG_PATH:$MACA_PATH/ompi/bin:$MACA_PATH/ucx/bin:/opt/mxdriver/bin:$PATH"
export LD_LIBRARY_PATH="$MACA_PATH/lib:$MACA_PATH/ompi/lib:$MACA_PATH/ucx/lib:/opt/mxdriver/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="/opt/mxdriver/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export C500_MAX_MODEL_LEN=33280 C500_MAX_NUM_SEQS=4 C500_GPU_MEM_FRACTION=0.85
export C500_ENABLE_MULTIMODAL=0 C500_PYTHON_DEPS="$here"
unset INFERLAB_ATTN_PROFILE_DIR VLLM_TORCH_PROFILER_DIR
mkdir "$run"
run=$(cd "$run" && pwd)
printf '%s\n' "$execution" > "$run/execution-mode.txt"
printf '%s\n' "$candidate" > "$run/candidate.txt"
mkdir "$run/source"
cp "$here"/{serving_compare.py,serving_worker.py,serving_release.py,run_serving_compare.sh,prepare.py} "$run/source/"
cp "$repo"/scripts/{start_vllm.sh,stop_vllm.sh,vllm_process.py,c500_triton_attention/sitecustomize.py} "$run/source/"
cp "$repo/benchmarks/serving/scheduler_probe.py" "$repo"/benchmarks/kv_cache/{quality.py,quality-cases.json} "$run/source/"
sha256sum "$run/source/"* > "$run/source.sha256"
python3 -P "$here/prepare.py" --candidate "$candidate" --output "$run/modules" > "$run/prepare.log"
flags=("${execution_flags[@]}" --attention-backend TRITON_ATTN --max-num-batched-tokens 2048
       --enable-chunked-prefill --enable-prefix-caching --worker-cls serving_worker.ServingWorker)
arm_dir=
stop_owned() {
    local closing_arm=$arm_dir
    arm_dir=
    if [[ -n "$closing_arm" && -f "$closing_arm/server/server.pid" ]]; then
        python3 -P "$here/serving_release.py" "$closing_arm" "$port" || return 1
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
for arm in baseline "$candidate"; do
    arm_dir="$run/$arm"
    mkdir "$arm_dir" "$arm_dir/provenance"
    mx-smi --show-process > "$arm_dir/before-process.txt"
    grep -q 'no process found' "$arm_dir/before-process.txt"
    export C500_ATTENTION_OVERRIDE_DIR="$run/modules/$arm" INFERLAB_ATTN_STARTUP_DIR="$arm_dir/provenance"
    INFERLAB_EXPECTED_ATTENTION_SHA256=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["modules"][sys.argv[2]])' "$run/modules/manifest.json" "$arm")
    export INFERLAB_EXPECTED_ATTENTION_SHA256
    date -u +%FT%TZ > "$arm_dir/start.utc"
    bash "$repo/scripts/start_vllm.sh" "$arm_dir/server" 0,1,2,3 "$port" \
        /data/models/gemma-4-31B-it gemma-4-31B-it 4 "${flags[@]}"
    deadline=$((SECONDS+900))
    until curl -fsS --max-time 3 "$base/health" >/dev/null 2>&1; do
        state=$(ps -o stat= -p "$(cat "$arm_dir/server/server.pid")" | tr -d ' ') || true
        [[ -n "$state" && "$state" != Z* && $SECONDS -lt $deadline ]] || exit 1
        sleep 2
    done
    python3 - "$arm_dir" <<'PY'
import json, os, sys
from pathlib import Path
arm = Path(sys.argv[1])
rows = [json.loads(p.read_bytes()) for p in (arm / "provenance").glob("rank-*.json")]
if len(rows) != 4 or {r["rank"] for r in rows} != {0,1,2,3} or len({r["pid"] for r in rows}) != 4:
    raise ValueError("Missing four distinct initialized TP workers")
for row in rows:
    if row["source_sha256"] != os.environ["INFERLAB_EXPECTED_ATTENTION_SHA256"]:
        raise ValueError("Mismatch between rank source and manifest")
    os.kill(row["pid"], 0)
os.kill(int((arm / "server/server.pid").read_text()), 0)
PY
    date -u +%FT%TZ > "$arm_dir/ready.utc"
    python3 -P "$here/serving_compare.py" run --base "$base" --arm "$arm" --out "$arm_dir/perf" \
        > "$arm_dir/performance.log" 2>&1
    date -u +%FT%TZ > "$arm_dir/performance-finished.utc"
    python3 -P "$repo/benchmarks/kv_cache/quality.py" run --endpoint "$base" --model gemma-4-31B-it \
        --output-dir "$arm_dir/quality" > "$arm_dir/quality.log" 2>&1
    stop_owned
done
python3 - "$run" "$candidate" <<'PY'
import json, shlex, sys
from pathlib import Path
root = Path(sys.argv[1])
candidate = sys.argv[2]
receipt = {}
for arm in ("baseline", candidate):
    directory = root / arm
    command = (directory / "server/command.sh").read_text().splitlines()
    argv = shlex.split(next(line for line in command if line.startswith("exec ")))
    workers = [json.loads(p.read_bytes()) for p in sorted((directory / "provenance").glob("rank-*.json"))]
    receipt[arm] = {"argv": argv, "device_selection": next(s for s in command if s.startswith("export CUDA_VISIBLE")),
                    "attention_source": [r["source_sha256"] for r in workers],
                    "backend_source": [r["backend_sha256"] for r in workers]}
with (root / "runtime-pair.json").open("x") as stream:
    json.dump(receipt, stream, indent=2)
for key in ("argv", "device_selection", "backend_source"):
    if receipt["baseline"][key] != receipt[candidate][key]:
        raise ValueError(f"The two launches differ in {key}")
if receipt["baseline"]["attention_source"] == receipt[candidate]["attention_source"]:
    raise ValueError("The two arms loaded identical attention code")
PY
python3 -P "$here/serving_compare.py" compare --baseline "$run/baseline/perf" \
    --candidate "$run/$candidate/perf" --output "$run/performance-compare.json"
python3 -P "$repo/benchmarks/kv_cache/quality.py" compare --baseline "$run/baseline/quality" \
    --candidate "$run/$candidate/quality" --output "$run/quality-compare.json"
