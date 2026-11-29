#!/usr/bin/env bash
set -e
export CUDA_VISIBLE_DEVICES=0\,1
export PYTHONPATH=/data/MetaX-InferLab/runs/tp2-topology-47oKJg/run/modules/baseline:/data/MetaX-InferLab/repo/kernels/attention_prefill${PYTHONPATH:+:$PYTHONPATH}
exec vllm serve /data/models/gemma-4-31B-it --served-model-name gemma-4-31B-it --tensor-parallel-size 2 --dtype bfloat16 --max-model-len 8448 --max-num-seqs 4 --gpu-memory-utilization 0.85 --host 127.0.0.1 --port 18425 --compilation-config \{\"mode\":3\,\"cudagraph_mode\":\"FULL_AND_PIECEWISE\"\,\"cudagraph_capture_sizes\":\[1\,2\,4\]\,\"max_cudagraph_capture_size\":4\} --attention-backend TRITON_ATTN --max-num-batched-tokens 2048 --enable-chunked-prefill --enable-prefix-caching --worker-cls serving_worker.ServingWorker --language-model-only 
