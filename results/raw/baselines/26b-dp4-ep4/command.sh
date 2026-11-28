#!/usr/bin/env bash
set -e
export CUDA_VISIBLE_DEVICES=0\,1\,2\,3
export PYTHONPATH=/data/C500-MoE-PDServe/scripts/c500_triton_attention${PYTHONPATH:+:$PYTHONPATH}
export MXSHMEM_LIB_PATH=/opt/maca/lib
export LD_LIBRARY_PATH=/opt/maca/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
exec vllm serve /data/models/gemma-4-26B-A4B-it --served-model-name gemma-4-26B-A4B-it --tensor-parallel-size 1 --dtype bfloat16 --max-model-len 4096 --max-num-seqs 4 --gpu-memory-utilization 0.85 --host 127.0.0.1 --port 8092 --attention-backend TRITON_ATTN --enable-expert-parallel --data-parallel-size 4 --data-parallel-size-local 4 --all2all-backend deepep_high_throughput --language-model-only 
