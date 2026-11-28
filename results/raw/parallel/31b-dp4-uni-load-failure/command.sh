#!/usr/bin/env bash
set -e
export CUDA_VISIBLE_DEVICES=0\,1\,2\,3
export PYTHONPATH=/data/MetaX-InferLab/benchmarks/serving/../../scripts/c500_triton_attention${PYTHONPATH:+:$PYTHONPATH}
exec vllm serve /data/models/gemma-4-31B-it --served-model-name gemma-4-31B-it --tensor-parallel-size 1 --dtype bfloat16 --max-model-len 4096 --max-num-seqs 4 --gpu-memory-utilization 0.97 --host 127.0.0.1 --port 18326 --enforce-eager --attention-backend TRITON_ATTN --data-parallel-size 4 --data-parallel-size-local 4 --api-server-count 1 --distributed-executor-backend uni --language-model-only 
