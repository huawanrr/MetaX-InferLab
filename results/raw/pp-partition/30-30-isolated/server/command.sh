#!/usr/bin/env bash
set -e
export CUDA_VISIBLE_DEVICES=0\,1
export PYTHONPATH=/data/MetaX-InferLab/runs/pp-isolated-cDI32v/replay/scripts/c500_triton_attention:/data/MetaX-InferLab/runs/pp-isolated-cDI32v/replay/benchmarks/serving${PYTHONPATH:+:$PYTHONPATH}
exec vllm serve /data/models/gemma-4-31B-it --served-model-name gemma-4-31B-it --tensor-parallel-size 1 --dtype bfloat16 --max-model-len 4096 --max-num-seqs 4 --gpu-memory-utilization 0.85 --host 127.0.0.1 --port 18411 --pipeline-parallel-size 2 --attention-backend TRITON_ATTN --enforce-eager --max-num-batched-tokens 2048 --no-enable-prefix-caching --kv-cache-memory-bytes 4294967296 --worker-cls pp_partition_worker.PartitionWorker --language-model-only 
