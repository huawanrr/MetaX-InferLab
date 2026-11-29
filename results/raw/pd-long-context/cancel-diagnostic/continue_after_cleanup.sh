#!/usr/bin/env bash
set -Eeuo pipefail
prior=$1
root=$2
while [[ ! -f "$prior/run.status" ]]; do sleep 3; done
trap 'status=$?; echo "$status" > "$root/run.status"; date -u +%FT%TZ > "$root/completed.utc"' EXIT
date -u +%FT%TZ > "$root/started.utc"
[[ $(cat "$prior/pd/matrix.status") == 0 ]] || { echo 'Previous matrix incomplete; no diagnostic launch'; exit 2; }
if ! /opt/conda/bin/python - "$prior" <<'PY'
from pathlib import Path
import json,sys
d=Path(sys.argv[1])/"pd"
release=json.loads((d/"port-release.json").read_text())
status=json.loads((d/"cancel/status.json").read_text())
assert not release["still_listening"]
sys.exit(0 if status["observation_complete"] and status["recovery_ok"] and not status["attribution_conclusive"] else 1)
PY
then
  echo 'No separate diagnostic selected after previous probe'; exit 0
fi
deadline=$((SECONDS + 60))
while ! mx-smi | grep -q 'no process found'; do
  (( SECONDS < deadline )) || { echo 'Four GPU release unconfirmed'; exit 3; }
  sleep 2
done
export VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=1800
cd "$root/source"
bash distributed/pd/run_sweep.sh "$root" cancel-only
