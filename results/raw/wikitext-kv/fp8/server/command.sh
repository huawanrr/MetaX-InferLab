#!/usr/bin/env bash
set -e
export CUDA_VISIBLE_DEVICES=0\,1
export PYTHONPATH=/data/MetaX-InferLab/scripts/c500_triton_attention:/data/MetaX-InferLab/benchmarks/kv_cache/corpus${PYTHONPATH:+:$PYTHONPATH}
exec vllm serve /data/models/gemma-4-26B-A4B-it --served-model-name gemma-4-26B-A4B-it --tensor-parallel-size 2 --dtype bfloat16 --max-model-len 512 --max-num-seqs 1 --gpu-memory-utilization 0.85 --host 127.0.0.1 --port 18407 --enforce-eager --attention-backend TRITON_ATTN --kv-cache-dtype fp8_e4m3 --enable-chunked-prefill --max-num-batched-tokens 64 --no-enable-prefix-caching --no-async-scheduling --kv-cache-memory-bytes 536870912 --scheduler-cls corpus_scheduler.CorpusScheduler --language-model-only 
