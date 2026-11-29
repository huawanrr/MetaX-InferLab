#!/usr/bin/env bash
set -e
export CUDA_VISIBLE_DEVICES=2\,3
export PYTHONPATH=/data/MetaX-InferLab/scripts/c500_triton_attention:/data/MetaX-InferLab/benchmarks/kv_cache${PYTHONPATH:+:$PYTHONPATH}
exec vllm serve /data/models/gemma-4-26B-A4B-it --served-model-name gemma-4-26B-A4B-it --tensor-parallel-size 2 --dtype bfloat16 --max-model-len 4096 --max-num-seqs 4 --gpu-memory-utilization 0.85 --host 127.0.0.1 --port 18327 --attention-backend TRITON_ATTN --kv-cache-dtype fp8_e4m3 --worker-cls kv_dtype_worker.CacheAuditWorker --no-enable-prefix-caching --enable-chunked-prefill --max-num-batched-tokens 2048 --enforce-eager --language-model-only 
