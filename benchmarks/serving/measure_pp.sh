#!/usr/bin/env bash
set -Eeuo pipefail
# Run against a ready localhost service. Save the semantic answer and individual timings.
run=$1
port=$2
model=$3
scripts=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
python3 - "$run" "$port" "$model" <<'PY'
import json, re, sys
from pathlib import Path
from urllib.request import Request, urlopen
root, port, model = sys.argv[1:]
data = {"model":model,"temperature":0,"max_tokens":64,"messages":[{"role":"user","content":"What is 6 times 7? Reply with only the number."}],"chat_template_kwargs":{"enable_thinking":False}}
req = Request(f"http://127.0.0.1:{port}/v1/chat/completions",data=json.dumps(data).encode(),headers={"Content-Type":"application/json"})
with urlopen(req, timeout=120) as response:
    result = json.load(response)
Path(root,"semantic.json").write_text(json.dumps(result,indent=2)+"\n")
answer = result["choices"][0]["message"]["content"]
if not re.fullmatch(r"\s*42[.!]?\s*", answer):
    raise SystemExit(f"Unexpected answer: {answer!r}")
PY
mx-smi --show-memory > "$run/gpu-memory.txt"
mx-smi --show-usage -j > "$run/gpu-live.log"
# mx-smi 2.3.4 emits a version banner before its JSON object and omits
# VRAM usage in JSON mode. Keep the plain-text memory measurement too.
python3 - "$run" <<'PY'
import json
from pathlib import Path
import sys
run = Path(sys.argv[1])
text = (run / "gpu-live.log").read_text()
data, _ = json.JSONDecoder().raw_decode(text[text.index("{"):])
(run / "gpu-live.json").write_text(json.dumps(data, indent=2) + "\n")
PY
python3 "$scripts/long_context_probe.py" --endpoint "http://127.0.0.1:$port" --model "$model" --output-dir "$run/probe" --cases 512:32
