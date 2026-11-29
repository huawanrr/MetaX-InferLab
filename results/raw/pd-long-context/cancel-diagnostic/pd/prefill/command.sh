#!/usr/bin/env bash
set -e
export CUDA_VISIBLE_DEVICES=0\,1
export PYTHONPATH=/data/MetaX-InferLab/runs/31b-long-pd-cancel-Z0Dsh5/source/scripts/c500_triton_attention:/data/MetaX-InferLab/runs/31b-long-pd-cancel-Z0Dsh5/source/distributed/pd${PYTHONPATH:+:$PYTHONPATH}
export VLLM_HOST_IP=127.0.0.1
export VLLM_MOONCAKE_BOOTSTRAP_PORT=8998
exec vllm serve /data/models/gemma-4-31B-it --served-model-name gemma-4-31B-it --tensor-parallel-size 2 --dtype bfloat16 --max-model-len 33280 --max-num-seqs 4 --gpu-memory-utilization 0.85 --host 127.0.0.1 --port 8010 --kv-transfer-config \{\"kv_connector\":\"MooncakeConnector\"\,\"kv_role\":\"kv_producer\"\,\"kv_connector_extra_config\":\{\"mooncake_protocol\":\"tcp\"\}\} --enforce-eager --attention-backend TRITON_ATTN --max-num-batched-tokens 2048 --enable-chunked-prefill --enable-prefix-caching --worker-cls mooncake_events.TransferObserver --enable-log-requests --max-log-len 1 --language-model-only 
