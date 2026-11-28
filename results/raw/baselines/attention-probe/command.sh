#!/usr/bin/env bash
set -u
root=/data/C500-MoE-PDServe
diag=$root/scripts/c500_triton_attention
run=$root/experiments/phase1_tp/20261127_attention_probe
export CUDA_VISIBLE_DEVICES=0
python3 -P "$diag/prepare.py" >"$run/prepare.log" 2>&1 || exit 1
timeout 140 python3 -P "$diag/probe.py" >"$run/original.log" 2>&1
printf '%s\n' "$?" >"$run/original.status"
PYTHONPATH="$diag${PYTHONPATH:+:$PYTHONPATH}" timeout 140 python3 -P "$diag/probe.py" >"$run/smaller_tile.log" 2>&1
status=$?
printf '%s\n' "$status" >"$run/smaller_tile.status"
exit "$status"
