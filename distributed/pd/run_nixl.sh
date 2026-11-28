#!/usr/bin/env bash
set -Eeuo pipefail
run=$1
here=$(cd "$(dirname "$0")" && pwd)
scripts=${INFERLAB_SERVING_SCRIPTS:-$here/../../scripts}
mkdir -p "$run"
[[ ! -e "$run/prefill/server.pid" && ! -e "$run/decode/server.pid" ]]
export C500_ATTENTION_OVERRIDE_DIR="$scripts/c500_triton_attention"
export VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1
model=/data/models/gemma-4-31B-it
served=gemma-4-31B-it
started=()
buffer=${INFERLAB_NIXL_BUFFER:-cpu}
case "$buffer" in cuda|cpu) ;; *) echo "Expected cuda or cpu buffer" >&2; exit 2 ;; esac
cache_args=()
if [[ $buffer == cpu ]]; then
  # Limit the host mirror on each rank while leaving enough space for 4096 tokens.
  cache_args+=(--kv-cache-memory-bytes 2684354560)
fi
cleanup() {
  for role in "${started[@]}"; do
    bash "$scripts/stop_vllm.sh" "$run/$role" || true
  done
}
trap cleanup EXIT
launch() {
  local role=$1 devices=$2 port=$3 side=$4
  local kv_role=kv_producer
  if [[ $role == decode ]]; then kv_role=kv_consumer; fi
  VLLM_NIXL_SIDE_CHANNEL_PORT=$side bash "$scripts/start_vllm.sh" "$run/$role" "$devices" "$port" "$model" "$served" 2 \
    --attention-backend TRITON_ATTN --enforce-eager "${cache_args[@]}" \
    --kv-transfer-config "{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"$kv_role\",\"kv_buffer_device\":\"$buffer\"}"
  started+=("$role")
}
launch prefill 0,1 18410 18510
launch decode 2,3 18420 18520
deadline=$((SECONDS+750))
for pair in prefill:18410 decode:18420; do
  role=${pair%:*}
  port=${pair#*:}
  until curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; do
    state=$(ps -o stat= -p "$(cat "$run/$role/server.pid")") || true
    [[ -n "$state" && "$state" != Z* && $SECONDS -lt $deadline ]] || { echo "$role exited or timed out"; exit 1; }
    sleep 3
  done
done
python3 "$here/verify_nixl.py" "$run/requests"
