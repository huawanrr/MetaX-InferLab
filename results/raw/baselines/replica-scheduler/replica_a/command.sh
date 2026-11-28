#!/usr/bin/env bash
set -e
export CUDA_VISIBLE_DEVICES=0\,1
export PYTHONPATH=/data/C500-MoE-PDServe/scripts/c500_triton_attention${PYTHONPATH:+:$PYTHONPATH}
exec vllm serve /data/models/gemma-4-26B-A4B-it --served-model-name gemma-4-26B-A4B-it --tensor-parallel-size 2 --dtype bfloat16 --max-model-len 4096 --max-num-seqs 4 --gpu-memory-utilization 0.85 --host 127.0.0.1 --port 8040 --attention-backend TRITON_ATTN --enable-expert-parallel --language-model-only 
