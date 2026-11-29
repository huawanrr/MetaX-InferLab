#!/usr/bin/env bash
# Compare two four-GPU deployments on identical token fixtures. Use a new root.
set -Eeuo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
scripts="$repo/scripts"
root=${1:?provide a new output root}
arm=${2:-all}
mkdir -p "$root"
root=$(cd "$root" && pwd)
if [[ $arm == all ]]; then
  [[ ! -e "$root/run.status" && ! -d "$root/tp4" && ! -d "$root/pd" ]] || exit 2
  trap 'status=$?; echo "$status" > "$root/run.status"; date -u +%FT%TZ > "$root/completed.utc"' EXIT
  date -u +%FT%TZ > "$root/started.utc"
  bash "$here/run_sweep.sh" "$root" tp4
  pd_status=0
  bash "$here/run_sweep.sh" "$root" pd || pd_status=$?
  if [[ -f "$root/pd/matrix.status" && $(cat "$root/pd/matrix.status") == 0 ]]; then
    /opt/conda/bin/python "$here/compare_sweep.py" "$root" --out "$root/comparison.json"
  fi
  exit "$pd_status"
fi
cancel_only=0
if [[ $arm == cancel-only ]]; then
  arm=pd
  cancel_only=1
fi
[[ $arm == tp4 || $arm == pd ]] || { echo 'Expected tp4, pd, all, or cancel-only' >&2; exit 2; }
dir="$root/$arm"
mkdir "$dir"
export MACA_PATH=${MACA_PATH:-/opt/maca}
export MACA_CLANG_PATH=${MACA_CLANG_PATH:-"$MACA_PATH/mxgpu_llvm/bin"}
export PATH="/opt/conda/bin:$MACA_CLANG_PATH:$MACA_PATH/ompi/bin:$MACA_PATH/ucx/bin:/opt/mxdriver/bin:$PATH"
export LD_LIBRARY_PATH="$MACA_PATH/lib:$MACA_PATH/ompi/lib:$MACA_PATH/ucx/lib:/opt/mxdriver/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="/opt/mxdriver/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
model=${C500_PD_MODEL:-/data/models/gemma-4-31B-it}
name=${model##*/}
export C500_MAX_MODEL_LEN=${C500_PD_MAX_MODEL_LEN:-33280} C500_MAX_NUM_SEQS=4
export C500_GPU_MEM_FRACTION=0.85
export C500_ATTENTION_OVERRIDE_DIR=${C500_ATTENTION_OVERRIDE_DIR:-"$scripts/c500_triton_attention"}
if [[ ! -s "$C500_ATTENTION_OVERRIDE_DIR/triton_unified_attention.py" ]]; then
  python3 -P "$C500_ATTENTION_OVERRIDE_DIR/prepare.py" > "$dir/attention-prepare.log"
fi
sha256sum "$C500_ATTENTION_OVERRIDE_DIR/triton_unified_attention.py" > "$dir/attention.sha256"
export C500_PYTHON_DEPS="$here${C500_PYTHON_DEPS:+:$C500_PYTHON_DEPS}"
export INFERLAB_MOONCAKE_EVENTS="$dir/connector-events"
mkdir "$INFERLAB_MOONCAKE_EVENTS"
flags=(--enforce-eager --attention-backend TRITON_ATTN --max-num-batched-tokens 2048
       --enable-chunked-prefill --enable-prefix-caching --worker-cls mooncake_events.TransferObserver)
cancel_options=()
if (( cancel_only )); then
  flags+=(--enable-log-requests --max-log-len 1)
  cancel_options=(--decode-request-log "$dir/decode/stdout.log")
fi
cases=()
if [[ -n ${C500_PD_CASES:-} ]]; then
  read -r -a selected <<< "$C500_PD_CASES"
  cases=(--cases "${selected[@]}")
fi
finish() {
  status=$?
  trap - EXIT
  set +e
  cleanup=0
  if [[ -f "$dir/proxy.pid" ]]; then
    /usr/bin/python3 - "$dir" <<'PY' || cleanup=1
import os, select, signal, sys
from pathlib import Path
run = Path(sys.argv[1])
pid = int((run/"proxy.pid").read_text())
try:
    fd = os.pidfd_open(pid)
except ProcessLookupError:
    sys.exit(0)
poll = select.poll()
poll.register(fd, select.POLLIN)
if not poll.poll(0):
    if not os.path.samefile(f"/proc/{pid}/fd/1", run/"proxy.log") or os.getpgid(pid) != pid:
        raise RuntimeError("Refusing to stop proxy with mismatched run log or process group")
    signal.pidfd_send_signal(fd, signal.SIGTERM)
    if not poll.poll(30000):
        signal.pidfd_send_signal(fd, signal.SIGKILL)
        if not poll.poll(5000):
            raise RuntimeError("Owned proxy is still alive after TERM and KILL")
os.close(fd)
PY
  fi
  for role in prefill decode server; do
    if [[ -f "$dir/$role/server.pid" ]]; then
      bash "$scripts/stop_vllm.sh" "$dir/$role" || cleanup=1
    fi
  done
  python3 - "$dir" "$arm" "${C500_PD_BASELINE_PORT:-18413}" <<'PY' || cleanup=1
import json, socket, sys, time
from pathlib import Path
out, arm, baseline = sys.argv[1:]
ports = [8010, 8020, 8030, 8998] if arm == "pd" else [int(baseline)]
deadline = time.monotonic() + 35
while True:
    listening = []
    for port in ports:
        with socket.socket() as client:
            client.settimeout(.3)
            if client.connect_ex(("127.0.0.1",port)) == 0:
                listening.append(port)
    if not listening or time.monotonic() >= deadline:
        break
    time.sleep(1)
Path(out, "port-release.json").write_text(json.dumps({"ports":ports,"still_listening":listening})+"\n")
raise SystemExit(bool(listening))
PY
  date -u +%FT%TZ > "$dir/stopped.utc"
  (( status != 0 || cleanup == 0 )) || status=1
  echo "$status" > "$dir/status"
  exit "$status"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
date -u +%FT%TZ > "$dir/start.utc"
if [[ $arm == pd ]]; then
  bash "$scripts/start_pd.sh" "$dir" "$model" "$name" "${flags[@]}"
  base=http://127.0.0.1:8030
  decode=http://127.0.0.1:8020
  http_timeout=${C500_PD_HTTP_TIMEOUT:-1800}
  more=(--prefill http://127.0.0.1:8010 --events "$INFERLAB_MOONCAKE_EVENTS")
else
  port=${C500_PD_BASELINE_PORT:-18413}
  bash "$scripts/start_vllm.sh" "$dir/server" 0,1,2,3 "$port" "$model" "$name" 4 "${flags[@]}"
  base="http://127.0.0.1:$port"
  http_timeout=${C500_PD_HTTP_TIMEOUT:-600}
  decode=$base
  more=()
  deadline=$((SECONDS + 900))
  until curl -fsS --max-time 3 "$base/health" >/dev/null 2>&1; do
    state=$(ps -o stat= -p "$(cat "$dir/server/server.pid")" | tr -d ' ') || true
    [[ -n $state && $state != Z* && $SECONDS -lt $deadline ]] || exit 1
    sleep 2
  done
fi
date -u +%FT%TZ > "$dir/ready.utc"
mx-smi --show-memory > "$dir/ready-memory.txt"
matrix_status=0
if (( ! cancel_only )); then
  python3 "$here/sweep.py" --base "$base" --decode "$decode" --model "$name" \
    --out "$dir/workload" --repeats "${C500_PD_REPEATS:-3}" --timeout "$http_timeout" \
    "${more[@]}" "${cases[@]}" || matrix_status=$?
  echo "$matrix_status" > "$dir/matrix.status"
  mx-smi --show-memory > "$dir/after-matrix-memory.txt"
fi
cancel_status=0
if [[ $arm == pd ]]; then
  python3 "$here/cancel_probe.py" --model "$name" --out "$dir/cancel" \
    --events "$INFERLAB_MOONCAKE_EVENTS" "${cancel_options[@]}" || cancel_status=$?
  echo "$cancel_status" > "$dir/cancel.status"
  if (( cancel_only )); then
    semantic_status=0
    python3 "$here/semantic_wave.py" --model "$name" \
      --out "$dir/cancel/semantic-wave.json" || semantic_status=$?
    echo "$semantic_status" > "$dir/semantic-wave.status"
    (( semantic_status == 0 )) || exit "$semantic_status"
  fi
fi
(( matrix_status == 0 )) || exit "$matrix_status"
exit "$cancel_status"
