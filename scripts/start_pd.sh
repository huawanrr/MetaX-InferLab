#!/usr/bin/env bash
set -Eeuo pipefail

run=$1
model=$2
served_name=$3
shift 3
scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
proxy=${C500_PD_PROXY_PATH:-"$scripts/mooncake_connector_proxy.py"}
prefill_port=8010
decode_port=8020
proxy_port=8030
bootstrap_port=8998

mkdir -p "$run"
[[ ! -e "$run/proxy.pid" ]] || { echo "Experiment already exists: $run" >&2; exit 1; }
if [[ ! -f $proxy ]]; then
  url=https://raw.githubusercontent.com/vllm-project/vllm/v0.28.0/examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py
  curl -fsSL --connect-timeout 8 --max-time 30 "$url" -o "$proxy.pending"
  mv "$proxy.pending" "$proxy"
fi
python3 - "$proxy" "$prefill_port" "$decode_port" "$proxy_port" "$bootstrap_port" <<'PY'
import hashlib
import socket
import sys
from pathlib import Path

source = Path(sys.argv[1]).read_bytes()
digest = hashlib.sha1(f"blob {len(source)}\0".encode() + source).hexdigest()
if digest != "09880a32aa3521a1f75d4c2a2a4980087d7b683e":
    raise SystemExit(f"Unexpected Mooncake proxy Git blob: {digest}")
for port in sys.argv[2:]:
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", int(port)))
        listener.listen(1)
PY

date -Is >"$run/start.txt"
cleanup_on_error() {
  trap - ERR
  for role in prefill decode; do
    if [[ -f "$run/$role/server.pid" ]]; then
      bash "$scripts/stop_vllm.sh" "$run/$role" || true
    fi
  done
  if [[ -n ${proxy_pid:-} ]]; then
    kill -TERM "$proxy_pid" 2>/dev/null || true
  fi
}
trap cleanup_on_error ERR
export VLLM_HOST_IP=127.0.0.1
export VLLM_MOONCAKE_BOOTSTRAP_PORT=$bootstrap_port
prefill='{"kv_connector":"MooncakeConnector","kv_role":"kv_producer","kv_connector_extra_config":{"mooncake_protocol":"tcp"}}'
decode='{"kv_connector":"MooncakeConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"mooncake_protocol":"tcp"}}'
C500_ATTENTION_OVERRIDE_DIR=${C500_PD_PREFILL_ATTENTION_OVERRIDE_DIR:-${C500_ATTENTION_OVERRIDE_DIR:-}} \
  bash "$scripts/start_vllm.sh" "$run/prefill" 0,1 "$prefill_port" "$model" "$served_name" 2 \
  --kv-transfer-config "$prefill" "$@"
bash "$scripts/start_vllm.sh" "$run/decode" 2,3 "$decode_port" "$model" "$served_name" 2 \
  --kv-transfer-config "$decode" "$@"
cp "$run/decode/server.pid" "$run/server.pid"

proxy_args=(python3 -u "$proxy" --prefill "http://127.0.0.1:$prefill_port" "$bootstrap_port"
  --decode "http://127.0.0.1:$decode_port" --host 127.0.0.1 --port "$proxy_port")
{
  printf '#!/usr/bin/env bash\nexec '
  printf '%q ' "${proxy_args[@]}"
  printf '\n'
} >"$run/proxy_command.sh"
setsid bash "$run/proxy_command.sh" >"$run/proxy.log" 2>&1 </dev/null &
proxy_pid=$!
python3 - "$scripts" "$run" "$proxy_pid" <<'PY'
import json
from pathlib import Path
import sys

sys.path.insert(0, sys.argv[1])
from vllm_process import proc_identity

identity = proc_identity(int(sys.argv[3]))
Path(sys.argv[2], "proxy-identity.json").write_text(json.dumps(identity) + "\n")
PY
printf '%s\n' "$proxy_pid" >"$run/proxy.pid"

deadline=$((SECONDS + 900))
until grep -q 'All prefiller instances are ready' "$run/proxy.log" &&
  curl -fsS --max-time 2 "http://127.0.0.1:$decode_port/health" >/dev/null 2>&1; do
  for file in "$run/prefill/server.pid" "$run/decode/server.pid" "$run/proxy.pid"; do
    pid=$(cat "$file")
    stat=$(ps -o stat= -p "$pid" | tr -d ' ') || true
    if [[ -z $stat || $stat == Z* ]]; then
      echo "Early process exit: $file" >&2
      false
    fi
  done
  if (( SECONDS >= deadline )); then
    echo "PD startup timed out" >&2
    false
  fi
  sleep 3
done
date -Is >"$run/ready.txt"
curl -fsS --max-time 4 "http://127.0.0.1:$bootstrap_port/query" >"$run/bootstrap.json"
trap - ERR
echo "PD ready on port $proxy_port"
