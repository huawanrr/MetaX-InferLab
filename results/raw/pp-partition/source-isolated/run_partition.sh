#!/usr/bin/env bash
set -Eeuo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
scripts=$(cd "$here/../../scripts" && pwd)
root=${1:?Expected a new output directory}
mkdir "$root"
root=$(cd "$root" && pwd)
port=${C500_PARTITION_PORT:-18411}
export C500_MAX_MODEL_LEN=4096 C500_MAX_NUM_SEQS=4 C500_GPU_MEM_FRACTION=0.85
export C500_ATTENTION_OVERRIDE_DIR=${C500_ATTENTION_OVERRIDE_DIR:-$scripts/c500_triton_attention}
export C500_PYTHON_DEPS="$here"
if [[ ! -s "$C500_ATTENTION_OVERRIDE_DIR/triton_unified_attention.py" ]]; then
    python -P "$C500_ATTENTION_OVERRIDE_DIR/prepare.py"
fi
read -r -a partitions <<< "${C500_PARTITIONS:-30,30 36,24}"
(( ${#partitions[@]} > 0 )) || { echo 'Expected at least one partition' >&2; exit 2; }
for split in "${partitions[@]}"; do
    if [[ ! $split =~ ^([1-9][0-9]?),([1-9][0-9]?)$ ]] || (( BASH_REMATCH[1] + BASH_REMATCH[2] != 60 )); then
        echo "Expected two positive layer counts totaling 60, got $split" >&2
        exit 2
    fi
done
for split in "${partitions[@]}"; do
    (
        run="$root/${split/,/-}"
        mkdir -p "$run/worker"
        export VLLM_PP_LAYER_PARTITION="$split" INFERLAB_PP_AUDIT="$run/worker"
        trap 'if [[ -f "$run/server/server.pid" ]]; then bash "$scripts/stop_vllm.sh" "$run/server"; fi' EXIT
        bash "$scripts/start_vllm.sh" "$run/server" "${C500_PARTITION_GPUS:-0,1}" "$port" \
            /data/models/gemma-4-31B-it gemma-4-31B-it 1 \
            --pipeline-parallel-size 2 --attention-backend TRITON_ATTN --enforce-eager \
            --max-num-batched-tokens 2048 --no-enable-prefix-caching \
            --kv-cache-memory-bytes 4294967296 --worker-cls pp_partition_worker.PartitionWorker
        deadline=$((SECONDS+900))
        until curl -fsS --max-time 3 "http://127.0.0.1:$port/health" >/dev/null 2>&1; do
            state=$(ps -o stat= -p "$(cat "$run/server/server.pid")" | tr -d ' ') || true
            [[ -n "$state" && "$state" != Z* && $SECONDS -lt $deadline ]] || exit 1
            sleep 3
        done
        date -u +%FT%TZ > "$run/ready.utc"
        bash "$here/measure_pp.sh" "$run" "$port" gemma-4-31B-it > "$run/semantic-probe.log" 2>&1
        python "$here/partition_client.py" --endpoint "http://127.0.0.1:$port" --out "$run/bursts"
        date -u +%FT%TZ > "$run/completed.utc"
    )
done
