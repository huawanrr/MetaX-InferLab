#!/usr/bin/env bash
set -Eeuo pipefail

run=$1
port=$2
model_dir=$3
served_model=$4
base_url="http://127.0.0.1:$port"
health_url="http://127.0.0.1:${C500_HEALTH_PORT:-$port}"
prefill_port=${C500_PREFILL_PORT:-}
mkdir -p "$run/bench"
sampler_pid=
stop_sampling() {
  if [[ -n $sampler_pid ]]; then
    kill "$sampler_pid" 2>/dev/null || true
    wait "$sampler_pid" 2>/dev/null || true
    sampler_pid=
  fi
}
trap stop_sampling EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

end=$((SECONDS + 900))
until curl -fsS --max-time 3 "$health_url/health" >/dev/null 2>&1; do
  [[ $SECONDS -lt $end ]] || { echo "Server readiness timeout" >&2; exit 1; }
  if [[ -f "$run/server.pid" ]]; then
    pid=$(cat "$run/server.pid")
    stat=$(ps -o stat= -p "$pid" | tr -d ' ') || true
    [[ -n $stat && $stat != Z* ]] || { echo "Server exited before readiness" >&2; exit 1; }
  fi
  sleep 3
done
[[ -e "$run/ready.txt" ]] || date -Is >"$run/ready.txt"
python3 - "$run" "$base_url" "$served_model" <<'PY'
import json
import re
import sys
from pathlib import Path
from urllib.request import Request, urlopen

run, base_url, model = sys.argv[1:]
cases = (
    ("smoke", "What is 6 times 7? Answer in one short sentence.", r"\b42\b"),
    ("smoke_geography", "What is the capital of France? Reply with only the city name.", r"\bParis\b"),
)
for label, prompt, expected in cases:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 64,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=120) as response:
        result = json.load(response)
    (Path(run) / f"{label}.json").write_text(json.dumps(result, indent=2) + "\n")
    answer = result["choices"][0]["message"].get("content") or ""
    if not re.search(expected, answer, flags=re.IGNORECASE):
        raise SystemExit(f"Semantic smoke failed: {prompt!r}: {answer!r}")
    print(f"{label}: {answer.strip()}", flush=True)
PY

snapshot_metrics() {
  local prefix=$1
  local position=$2
  curl -fsS --max-time 5 "$health_url/metrics" >"$prefix.$position.prom"
  if [[ -n $prefill_port ]]; then
    curl -fsS --max-time 5 "http://127.0.0.1:$prefill_port/metrics" >"$prefix.prefill.$position.prom"
  fi
}

read -r -a inputs <<< "${C500_BENCH_INPUTS:-512 2048}"
read -r -a concurrencies <<< "${C500_BENCH_CONCURRENCIES:-1 4}"
for input_len in "${inputs[@]}"; do
  for concurrency in "${concurrencies[@]}"; do
    for repeat in 1 2 3; do
      id="i${input_len}_o128_c${concurrency}_r${repeat}"
      prefix="$run/bench/$id"
      date -Is >"$prefix.start"
      snapshot_metrics "$prefix" before
      (
        while true; do
          date -Is
          mx-smi --show-usage --show-memory -j
          sleep 3
        done
      ) >"$prefix.mx-smi.log" 2>&1 &
      sampler_pid=$!
      args=(vllm bench serve --backend openai --base-url "$base_url" --endpoint /v1/completions
        --model "$model_dir" --served-model-name "$served_model" --dataset-name random
        --random-input-len "$input_len" --random-output-len 128 --random-range-ratio 0
        --max-concurrency "$concurrency" --request-rate inf --num-prompts 12 --num-warmups 2
        --seed "$repeat" --temperature 0 --ignore-eos --disable-tqdm
        --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99
        --save-result --save-detailed --result-dir "$run/bench" --result-filename "$id.json")
      printf '%q ' "${args[@]}" >"$prefix.command"
      printf '\n' >>"$prefix.command"
      timeout 420 "${args[@]}" >"$prefix.stdout" 2>"$prefix.stderr"
      stop_sampling
      snapshot_metrics "$prefix" after
      python3 - "$prefix.json" <<'PY'
import json
import sys
from pathlib import Path
result = json.loads(Path(sys.argv[1]).read_text())
if result.get("completed") != 12 or result.get("failed", 0) != 0:
    raise SystemExit(f"Incomplete benchmark: {sys.argv[1]}")
PY
      printf '%s completed %s\n' "$(date -Is)" "$id"
    done
  done
done
