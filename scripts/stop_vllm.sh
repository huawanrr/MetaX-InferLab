#!/usr/bin/env bash
set -Eeuo pipefail
run=$1
pid=$(cat "$run/server.pid")
if ! command=$(ps -o args= -p "$pid"); then
  exit 0
fi
group=$(ps -o pgid= -p "$pid" | tr -d ' ')
if [[ $command != *'vllm serve /data/models/gemma-4-'* || $group != "$pid" ]]; then
  [[ $command == *'<defunct>'* ]] && exit 0
  echo "Unexpected process for $run: PID $pid" >&2
  exit 1
fi
kill -TERM "$pid"
for n in {1..30}; do
  [[ $(ps -o stat= -p "$pid" | tr -d ' ') =~ ^[^Z] ]] || exit 0
  sleep 1
done
echo "vLLM did not exit after TERM: PID $pid" >&2
exit 1
