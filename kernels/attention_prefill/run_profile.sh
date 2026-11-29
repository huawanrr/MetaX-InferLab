#!/usr/bin/env bash
set -Eeuo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
run=${1:?Expected a new output directory}
export MACA_PATH=${MACA_PATH:-/opt/maca}
export MACA_CLANG_PATH=${MACA_CLANG_PATH:-"$MACA_PATH/mxgpu_llvm/bin"}
export PATH="/opt/conda/bin:$MACA_CLANG_PATH:$MACA_PATH/ompi/bin:$MACA_PATH/ucx/bin:/opt/mxdriver/bin:$PATH"
export LD_LIBRARY_PATH="$MACA_PATH/lib:$MACA_PATH/ompi/lib:$MACA_PATH/ucx/lib:/opt/mxdriver/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="/opt/mxdriver/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
mx-smi --show-process | grep -q 'no process found'
mkdir "$run"
run=$(cd "$run" && pwd)
export C500_ATTENTION_OVERRIDE_DIR="$run/modules/baseline"
export C500_PYTHON_DEPS="$here" INFERLAB_ATTN_PROFILE_DIR="$run/attention-calls"
export C500_MAX_MODEL_LEN=33280 C500_MAX_NUM_SEQS=4 C500_GPU_MEM_FRACTION=0.85
export C500_ENABLE_MULTIMODAL=0
port=${C500_ATTENTION_PROFILE_PORT:-18421}
finish() {
    status=$?
    trap - EXIT
    if [[ -f "$run/server/server.pid" ]]; then
        python -P "$here/serving_release.py" "$run" "$port" || status=1
    fi
    date -u +%FT%TZ > "$run/stopped.utc"
    echo "$status" > "$run/status"
    exit "$status"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
mkdir "$run/source" "$run/trace"
cp "$here/"*.py "$here/run_profile.sh" "$run/source/"
cp "$repo/benchmarks/serving/scheduler_probe.py" "$repo/tools/trace_analyzer/moe.py" "$run/source/"
cp "$repo/scripts/start_vllm.sh" "$repo/scripts/stop_vllm.sh" "$repo/scripts/vllm_process.py" "$run/source/"
sha256sum "$run/source/"* > "$run/source.sha256"
python -P "$here/prepare.py" --output "$run/modules" > "$run/prepare.log"
config=$(python -c 'import json,sys; print(json.dumps({"profiler":"torch","torch_profiler_dir":sys.argv[1],"torch_profiler_record_shapes":False,"torch_profiler_with_stack":False,"ignore_frontend":True}))' "$run/trace")
bash "$repo/scripts/start_vllm.sh" "$run/server" 0,1,2,3 "$port" \
    /data/models/gemma-4-31B-it gemma-4-31B-it 4 \
    --enforce-eager --attention-backend TRITON_ATTN --max-num-batched-tokens 2048 \
    --enable-chunked-prefill --enable-prefix-caching \
    --worker-cls profile_worker.PrefillProfileWorker --profiler-config "$config"
deadline=$((SECONDS+900))
until curl -fsS --max-time 3 "http://127.0.0.1:$port/health" >/dev/null 2>&1; do
    state=$(ps -o stat= -p "$(cat "$run/server/server.pid")" | tr -d ' ') || true
    [[ -n "$state" && "$state" != Z* && $SECONDS -lt $deadline ]] || exit 1
    sleep 2
done
python -P - "$run" <<'PY'
import json, os, sys
from pathlib import Path
run = Path(sys.argv[1])
manifest = json.loads((run / "modules/manifest.json").read_bytes())
expected = manifest["modules"]["baseline"]
installed = sorted((run / "attention-calls").glob("rank-*-installed.json"))
rows = [json.loads(path.read_bytes()) for path in installed]
if len(rows) != 4 or {row["rank"] for row in rows} != set(range(4)):
    raise RuntimeError("The four workers from this run have not installed the observer")
for row in rows:
    if row["attention_source_sha256"] != expected or len(row["attention_layers"]) != 60:
        raise RuntimeError("Observed worker source or layer count differs from the baseline")
    os.kill(row["worker_pid"], 0)
os.kill(int((run / "server/server.pid").read_text()), 0)
PY
date -u +%FT%TZ > "$run/ready.utc"
python -P "$here/capture_profile.py" --base "http://127.0.0.1:$port" --out "$run/requests"
python -P "$here/profile_report.py" --worker "$run/attention-calls" --trace "$run/trace" \
    --output "$run/attached-kernels.json"
