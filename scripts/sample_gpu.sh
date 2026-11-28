#!/usr/bin/env bash
set -Eeuo pipefail
run=$1
pid=$(cat "$run/server.pid")
while true; do
  stat=$(ps -o stat= -p "$pid" | tr -d ' ') || break
  [[ -n $stat && $stat != Z* ]] || break
  date -Is
  mx-smi
  sleep 3
done
