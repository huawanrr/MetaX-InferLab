#!/usr/bin/env bash
set -Eeuo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
corpus="$here/../corpus"
scripts=$(cd "$here/../../../scripts" && pwd)
root=${1:?new output directory}
samples=${2:?private WikiText fixture}
arm=${3:?bf16, unit, calibrated or tokenhead}
mkdir -p "$root"
root=$(cd "$root" && pwd)
out="$root/$arm"
mkdir "$out"
case "$arm" in
  bf16) dtype=bfloat16; label=bf16 ;;
  unit|calibrated) dtype=fp8_e4m3; label=fp8 ;;
  tokenhead) dtype=fp8_per_token_head; label=fp8 ;;
  *) exit 2 ;;
esac
if [[ $arm == calibrated ]]; then export C500_SCALE_FILE="$root/static-scales.json"; test -s "$C500_SCALE_FILE"; else unset C500_SCALE_FILE; fi
port=${C500_SCALE_PORT:-18417}
model=${C500_KV_MODEL:-/data/models/gemma-4-26B-A4B-it}
export C500_MAX_MODEL_LEN=512 C500_MAX_NUM_SEQS=1 C500_GPU_MEM_FRACTION=0.85
export C500_ATTENTION_OVERRIDE_DIR="$scripts/c500_triton_attention" C500_PYTHON_DEPS="$here:$corpus"
export INFERLAB_CORPUS_TRACE="$out/chunks.jsonl" C500_SCALE_OUTPUT="$out"
date -u +%FT%TZ > "$out/start.utc"
bash "$scripts/start_vllm.sh" "$out/server" "${C500_SCALE_GPUS:-2,3}" "$port" "$model" "${model##*/}" 2 \
 --enforce-eager --attention-backend TRITON_ATTN --kv-cache-dtype "$dtype" --worker-cls scale_worker.ScaleWorker \
 --enable-chunked-prefill --max-num-batched-tokens 64 --no-enable-prefix-caching --no-async-scheduling \
 --kv-cache-memory-bytes 536870912 --scheduler-cls corpus_scheduler.CorpusScheduler
trap 'bash "$scripts/stop_vllm.sh" "$out/server"; date -u +%FT%TZ > "$out/stopped.utc"' EXIT
pid=$(cat "$out/server/server.pid")
deadline=$((SECONDS+720))
until curl -fsS --max-time 3 "http://127.0.0.1:$port/health" >/dev/null 2>&1; do
 state=$(ps -o stat= -p "$pid" | tr -d ' ') || true
 [[ -n $state && $state != Z* && $SECONDS -lt $deadline ]] || exit 1
 sleep 2
done
date -u +%FT%TZ > "$out/ready.utc"
python3 "$here/calibrate.py" prompt --url "http://127.0.0.1:$port" --model "${model##*/}" --out "$out"
if [[ $arm == bf16 ]]; then python3 "$here/calibrate.py" derive --out "$out" --scales "$root/static-scales.json"; fi
python3 "$corpus/score.py" --base-url "http://127.0.0.1:$port" --model "${model##*/}" --label "$label" --samples "$samples" --trace "$out/chunks.jsonl" --out "$out/scores.json"
