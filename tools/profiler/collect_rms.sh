#!/usr/bin/env bash
set -Eeuo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
out=$(realpath -m "${1:?Pass an output directory}")
mkdir -p "$out"
cd "$out"
sdk=${MACA_PATH:-/opt/maca}
export MCTX_TARGET_PROFILE_PATH="$PWD"
cp "$sdk/samples/0_Introduction/profilerScope/profiling_read.json" .
sed 's/"profile_from_start": true/"profile_from_start": false/' \
  "$sdk/samples/0_Introduction/profilerScope/mcProfiler.json" > mcProfiler.json
"$sdk/bin/mcTracer" --odname mctrace python -u "$root/kernels/benchmark.py" \
  rms measurement --rows 8192 --method mcoplib --rounds 1 --inner 1 --counters
