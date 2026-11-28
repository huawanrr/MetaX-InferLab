#!/usr/bin/env bash
set -e
export CUDA_VISIBLE_DEVICES=0\,1\,2\,3
export PYTHONPATH=/data/C500-MoE-PDServe/scripts/c500_triton_attention${PYTHONPATH:+:$PYTHONPATH}
exec vllm serve /data/models/gemma-4-31B-it --served-model-name gemma-4-31B-it --tensor-parallel-size 1 --dtype bfloat16 --max-model-len 4096 --max-num-seqs 4 --gpu-memory-utilization 0.85 --host 127.0.0.1 --port 18331 --pipeline-parallel-size 4 --attention-backend TRITON_ATTN --enforce-eager --profiler-config \{\"profiler\":\ \"torch\"\,\ \"torch_profiler_dir\":\ \"/data/MetaX-InferLab/runs/31b-pp4-IO5Yab/trace\"\,\ \"ignore_frontend\":\ true\,\ \"torch_profiler_with_stack\":\ false\,\ \"torch_profiler_dump_cuda_time_total\":\ false\} --language-model-only 
