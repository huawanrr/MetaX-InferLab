#!/usr/bin/env bash
set -euo pipefail
repo=/data/MetaX-InferLab
initial=$1
root=$2
while [[ ! -f "$initial/run.status" ]]; do sleep 3; done
[[ -f "$initial/pd/matrix.status" && $(cat "$initial/pd/matrix.status") != 0 ]] || exit 2
/usr/bin/python3 - "$initial/pd/port-release.json" <<'PY'
import json,sys
assert not json.load(open(sys.argv[1]))["still_listening"]
PY
while ! mx-smi | grep -q 'no process found'; do sleep 3; done
cd "$repo"
export C500_PD_CASES='32768:512:4' C500_PD_REPEATS=3 C500_PD_HTTP_TIMEOUT=1800 VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=1800
date -u +%FT%TZ > "$root/started.utc"
trap 'status=$?; echo "$status" > "$root/run.status"; date -u +%FT%TZ > "$root/completed.utc"' EXIT
bash distributed/pd/run_sweep.sh "$root" pd
