#!/usr/bin/env bash
set -e
export CUDA_VISIBLE_DEVICES=0\,1
export PYTHONPATH=/data/MetaX-InferLab/distributed/pd/../../scripts/c500_triton_attention${PYTHONPATH:+:$PYTHONPATH}
export VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1
export VLLM_NIXL_SIDE_CHANNEL_PORT=18510
exec vllm serve /data/models/gemma-4-31B-it --served-model-name gemma-4-31B-it --tensor-parallel-size 2 --dtype bfloat16 --max-model-len 4096 --max-num-seqs 4 --gpu-memory-utilization 0.85 --host 127.0.0.1 --port 18410 --attention-backend TRITON_ATTN --enforce-eager --kv-transfer-config \{\"kv_connector\":\"NixlConnector\"\,\"kv_role\":\"kv_producer\"\} --language-model-only 
