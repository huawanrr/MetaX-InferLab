#!/usr/bin/env bash
set -e
export CUDA_VISIBLE_DEVICES=2\,3
export PYTHONPATH=/data/C500-MoE-PDServe/scripts/c500_triton_attention${PYTHONPATH:+:$PYTHONPATH}
exec vllm serve /data/models/gemma-4-31B-it --served-model-name gemma-4-31B-it --tensor-parallel-size 2 --dtype bfloat16 --max-model-len 4096 --max-num-seqs 4 --gpu-memory-utilization 0.85 --host 127.0.0.1 --port 18420 --attention-backend TRITON_ATTN --enforce-eager --kv-cache-memory-bytes 2684354560 --kv-transfer-config \{\"kv_connector\":\"NixlConnector\"\,\"kv_role\":\"kv_consumer\"\,\"kv_buffer_device\":\"cpu\"\} --language-model-only 
