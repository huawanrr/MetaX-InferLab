#!/usr/bin/env bash
set -e
export CUDA_VISIBLE_DEVICES=2\,3
export PYTHONPATH=/data/C500-MoE-PDServe/scripts/c500_triton_attention${PYTHONPATH:+:$PYTHONPATH}
export VLLM_HOST_IP=127.0.0.1
export VLLM_MOONCAKE_BOOTSTRAP_PORT=8998
exec vllm serve /data/models/gemma-4-26B-A4B-it --served-model-name gemma-4-26B-A4B-it --tensor-parallel-size 2 --dtype bfloat16 --max-model-len 4096 --max-num-seqs 4 --gpu-memory-utilization 0.85 --host 127.0.0.1 --port 8020 --kv-transfer-config \{\"kv_connector\":\"MooncakeConnector\"\,\"kv_role\":\"kv_consumer\"\,\"kv_connector_extra_config\":\{\"mooncake_protocol\":\"tcp\"\}\} --enable-expert-parallel --attention-backend TRITON_ATTN --language-model-only 
