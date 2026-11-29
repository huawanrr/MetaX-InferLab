#!/usr/bin/env bash
# Score both cache formats on one pair of C500s. The sample file stays outside Git.
set -Eeuo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
scripts=$(cd "$here/../../../scripts" && pwd)
action=${1:?Expected all, start, score or stop}
out=${2:?Expected an experiment directory}
mkdir -p "$out"
out=$(cd "$out" && pwd)
if [[ $action == all ]]; then
    samples=${3:?Expected the path to the prepared corpus samples}
    test -s "$samples"
    for arm in bf16 fp8; do
        (
            trap 'if [[ -f "$out/$arm/server/server.pid" ]]; then bash "$here/run.sh" stop "$out" "$arm"; fi' EXIT
            bash "$here/run.sh" start "$out" "$arm"
            bash "$here/run.sh" score "$out" "$arm" "$samples"
        )
    done
    "${C500_PYTHON:-python}" "$here/compare.py" --bf16 "$out/bf16/scores.json" \
        --fp8 "$out/fp8/scores.json" --out "$out/comparison.json"
    exit 0
fi
arm=${3:?Expected bf16 or fp8}
case "$arm" in
    bf16) dtype=bfloat16 ;;
    fp8)  dtype=fp8_e4m3 ;;
    *) exit 2 ;;
esac
dir="$out/$arm"
case "$action" in
    start)
        mkdir "$dir"
        model=${C500_KV_MODEL:-/data/models/gemma-4-26B-A4B-it}
        port=${C500_CORPUS_PORT:-18407}
        printf '%s\n' "$port" > "$dir/port"
        printf '%s\n' "${model##*/}" > "$dir/served-model"
        export C500_MAX_MODEL_LEN=512 C500_MAX_NUM_SEQS=1 C500_GPU_MEM_FRACTION=0.85
        export C500_ATTENTION_OVERRIDE_DIR=${C500_ATTENTION_OVERRIDE_DIR:-"$scripts/c500_triton_attention"}
        export C500_PYTHON_DEPS="$here" INFERLAB_CORPUS_TRACE="$dir/chunks.jsonl"
        date -u +%FT%TZ > "$dir/start.utc"
        bash "$scripts/start_vllm.sh" "$dir/server" "${C500_CORPUS_GPUS:-0,1}" "$port" "$model" "${model##*/}" 2 \
            --enforce-eager --attention-backend TRITON_ATTN --kv-cache-dtype "$dtype" \
            --enable-chunked-prefill --max-num-batched-tokens 64 --no-enable-prefix-caching \
            --no-async-scheduling --kv-cache-memory-bytes 536870912 --scheduler-cls corpus_scheduler.CorpusScheduler
        deadline=$((SECONDS + 720))
        until curl -fsS --max-time 3 "http://127.0.0.1:$port/health" >/dev/null 2>&1; do
            state=$(ps -o stat= -p "$(cat "$dir/server/server.pid")" | tr -d ' ') || true
            if [[ -z $state || $state == Z* || $SECONDS -ge $deadline ]]; then
                bash "$scripts/stop_vllm.sh" "$dir/server"
                exit 1
            fi
            sleep 2
        done
        date -u +%FT%TZ > "$dir/ready.utc"
        ;;
    score)
        samples=${4:?Expected the path to the prepared corpus samples}
        test ! -e "$dir/scores.json"
        "${C500_PYTHON:-python}" "$here/score.py" --base-url "http://127.0.0.1:$(cat "$dir/port")" \
            --model "$(cat "$dir/served-model")" --samples "$samples" --trace "$dir/chunks.jsonl" \
            --out "$dir/scores.json" --label "$arm"
        ;;
    stop)
        bash "$scripts/stop_vllm.sh" "$dir/server"
        date -u +%FT%TZ > "$dir/stopped.utc"
        ;;
    *) exit 2 ;;
esac
