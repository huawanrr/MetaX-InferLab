#!/usr/bin/env bash
set -e
export CUDA_VISIBLE_DEVICES=0\,1\,2\,3
export PYTHONPATH=/data/MetaX-InferLab/scripts/c500_triton_attention:/data/MetaX-InferLab/distributed/pd${PYTHONPATH:+:$PYTHONPATH}
exec vllm serve /data/models/gemma-4-31B-it --served-model-name gemma-4-31B-it --tensor-parallel-size 4 --dtype bfloat16 --max-model-len 33280 --max-num-seqs 4 --gpu-memory-utilization 0.85 --host 127.0.0.1 --port 18413 --enforce-eager --attention-backend TRITON_ATTN --max-num-batched-tokens 2048 --enable-chunked-prefill --enable-prefix-caching --worker-cls mooncake_events.TransferObserver --language-model-only 
