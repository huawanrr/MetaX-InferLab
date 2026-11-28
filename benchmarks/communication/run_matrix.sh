#!/usr/bin/env bash
set -Eeuo pipefail

run=$1
mkdir -p "$run"
run=$(cd "$run" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MXSHMEM_LIB_PATH=${MXSHMEM_LIB_PATH:-/opt/maca/lib}
export LD_LIBRARY_PATH="$MXSHMEM_LIB_PATH:${LD_LIBRARY_PATH:-}"

CUDA_VISIBLE_DEVICES=0,1,2,3 python "$here/peer_copy.py" --output "$run/peer-copy.json"

# The physical ordering is recorded in each output; group ranks remain logical.
for dtype in bfloat16 float16 float32 int32; do
    CUDA_VISIBLE_DEVICES=0,1,2,3 timeout 240 torchrun --standalone --nproc-per-node=4 \
        "$here/collective_probe.py" --output "$run/collective-$dtype.json" --dtype "$dtype" \
        --ops all_reduce all_gather all_to_all_single --groups 0,1,2,3 \
        --sizes-kib 4 64 1024 16384 65536 --rounds 3 --warmups 2 --samples 5
done
CUDA_VISIBLE_DEVICES=0,2,1,3 timeout 240 torchrun --standalone --nproc-per-node=4 \
    "$here/collective_probe.py" --output "$run/collective-interleaved.json" --dtype bfloat16 \
    --ops all_reduce all_gather all_to_all_single --groups 0,1,2,3 --sizes-kib 4 64 1024 16384 65536 \
    --rounds 3 --warmups 2 --samples 5

for ranks in 4 2; do
    devices=0,1,2,3
    if [[ $ranks == 2 ]]; then devices=0,1; fi
    CUDA_VISIBLE_DEVICES=$devices timeout 360 torchrun --standalone --nproc-per-node="$ranks" \
        "$here/deepep_probe.py" --output "$run/deepep-${ranks}gpu.json" --tokens 128 512 2048 8192 \
        --patterns balanced hot_rank0 single_rank0 --rounds 3 --warmups 2 --samples 5
done
