#!/usr/bin/env bash
set -e
export CUDA_VISIBLE_DEVICES=0\,1\,2\,3
export PYTHONPATH=/data/MetaX-InferLab/runs/attention-profile-2BEXUi/profile/modules/baseline:/data/MetaX-InferLab/repo/kernels/attention_prefill${PYTHONPATH:+:$PYTHONPATH}
exec vllm serve /data/models/gemma-4-31B-it --served-model-name gemma-4-31B-it --tensor-parallel-size 4 --dtype bfloat16 --max-model-len 33280 --max-num-seqs 4 --gpu-memory-utilization 0.85 --host 127.0.0.1 --port 18421 --enforce-eager --attention-backend TRITON_ATTN --max-num-batched-tokens 2048 --enable-chunked-prefill --enable-prefix-caching --worker-cls profile_worker.PrefillProfileWorker --profiler-config \{\"profiler\":\ \"torch\"\,\ \"torch_profiler_dir\":\ \"/data/MetaX-InferLab/runs/attention-profile-2BEXUi/profile/trace\"\,\ \"torch_profiler_record_shapes\":\ false\,\ \"torch_profiler_with_stack\":\ false\,\ \"ignore_frontend\":\ true\} --language-model-only 
