# 31B TP4 的 Decode Graph 静态核对

这版 vLLM-MetaX 接受独立设置模型编译和设备图。指定 `mode=0` 会绕过模型的 TorchDynamo/Inductor 编译。`FULL_DECODE_ONLY` 允许 worker 在固定形状上调用 `torch.cuda.CUDAGraph` 录图和回放。C500 平台通过 `torch.cuda` 暴露 MACA 图能力。手写 Triton 内核仍可触发自身 JIT。本次读取镜像源码，在 CPU 上核验了三种设置的配置规范化、builder 阈值，以及七种调度形状的 uniform 判定和 batch padding。[源码指纹与 CPU 结果](source-evidence.json)

## 哪些 token 会进图

关闭 speculative decoding 时，dispatcher 将每条请求本步均调度一个 token 的 batch 判为 uniform。1、2、3、4 条请求分别可命中图尺寸 1、2、4、4；任一请求本步需两个及以上 token，则走 eager。判断依据是调度形状，恰好只剩一个 token 的 Prefill 尾块也可能命中。普通多 token Prefill 保持 eager。此结论以纯文本、单实例 TP4、SP 关闭、无 KV connector、无 cascade 等额外降级条件为前提。

31B 的全局层每 rank 为 Q8/KV1、head 512、页长 32；滑窗层为 Q8/KV4、head 256、页长 16。runner 取各 KV group 所用 builder 的最低 graph 能力；此处都使用声明 `ALWAYS` 的 MetaX Triton builder。两臂统一固定兼容源的 head-512 BF16 tile 16、stage 1。TP capture 进入通信组上下文，MetaX 关闭 custom all-reduce，PyNCCL 路径由镜像映射至 `mcclAllReduce`。四个 rank 是否成功录图、实际 collective 分支及 replay 情况须由运行记录确认。

| 源码计算值 | 旧长输入设置 `--enforce-eager` | 新控制臂 `mode=0/NONE` | 新候选臂 `mode=0/FULL_DECODE_ONLY` |
|---|---:|---:|---:|
| 规范化后的 capture sizes / max | [] / 0 | [] / 0 | [1, 2, 4] / 4 |
| `num_par_softmax_segments` | 16 | 16 | 16 |
| `seq_threshold_3D` | 32 | 32 | 4 |
| FP32 `softmax_segm_output` 形状 | [32, 8, 16, 512] | [32, 8, 16, 512] | [4, 8, 16, 512] |

两种控制都得到 32。旧设置强制写入 `mode=0/NONE`。新控制显式指定 `NONE`，优化级别只填充尚未指定的字段。`VllmConfig._set_cudagraph_sizes` 仅在未强制 eager 且图模式非 `NONE` 时生成尺寸，否则写入空列表和上限 0。builder 先计算 128 ÷ 4 = 32，只有启用完整 Decode 图时才按最接近的 capture size 重选阈值，故候选得到 4。这两个判断分别位于 `vllm/config/vllm.py:1924–1928,2045–2051` 与 `vllm_metax/v1/attention/backends/triton_attn.py:127–157`。

分母 4 来自模型级每 rank 最大 KV 头数，具体全局层的 forward 仍是 KV1。阈值与分段数均未直接读取 `max_model_len` 或 `max_num_seqs`。后者能通过默认 capture sizes 间接影响图模式下的阈值。中间缓冲可用、batch invariance 关闭时，两臂的 1–4 条单 token 请求均符合 3D 分支，普通多 token Prefill 走 2D。候选的 capture 元数据会把序列长度填成 1，因此还须在真实长位置检查输出和 replay。

## 后续实验的最小候选命令

在四张已释放的 C500、已配置的 MACA 环境中，从远端仓库根目录运行。此命令仅供后续实验使用。

```bash
RUN=$(mktemp -d /data/MetaX-InferLab/runs/decode-graph-XXXXXX)
python3 -P kernels/attention_prefill/prepare.py --output "$RUN/modules"
export C500_MAX_MODEL_LEN=33280 C500_MAX_NUM_SEQS=4 C500_GPU_MEM_FRACTION=0.85
export C500_ENABLE_MULTIMODAL=0 C500_ATTENTION_OVERRIDE_DIR="$RUN/modules/baseline"
CFG='{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4],"max_cudagraph_capture_size":4}'
bash scripts/start_vllm.sh "$RUN/server" 0,1,2,3 18425 /data/models/gemma-4-31B-it gemma-4-31B-it 4 \
  --attention-backend TRITON_ATTN --enable-chunked-prefill --max-num-batched-tokens 2048 \
  --enable-prefix-caching --compilation-config "$CFG"
```

测完后用 `bash scripts/stop_vllm.sh "$RUN/server"` 回收。对照臂使用新的运行目录，仅把 `CFG` 设为 `'{"mode":0,"cudagraph_mode":"NONE"}'`。两臂都省略会强制关图的 `--enforce-eager`。保持相同输入并为每次请求单独设置 cache salt，检查 prefix hit 增量为零。建议用短输入、长 Decode，在 c1/2/4 分别采集 TPOT、逐 token 间隔、生成 ID 和功能题结果。单独保存四个 rank 的 capture 与通信 trace、真实长位置 replay、启动时长和内存，性能计时窗口关闭 profiler。

历史短基线是 4,096 context、mode 3、`FULL_AND_PIECEWISE`、capture sizes 1/2/4/8，已有设备图捕获。当前长 PD 使用 eager，计划中的 Attention 设备侧归因也采用 eager。Attention 服务 A/B 还可在两臂统一选择 compiled 模式（mode 3、`FULL_AND_PIECEWISE`、1/2/4）。本次静态核对未执行这轮 Attention GPU 实验。上面的 mode 0 对照用于拆分 Decode 执行开销，历史短基线另行报告。若 Prefill tile 在 eager 中有收益，还应在两臂同为已编译且启图的配置下复核。是否值得优先于继续改 RMSNorm，可由短输入长 Decode 的逐 token 时间和 host launch trace 判断。[历史引擎配置](../baselines/31b-tp4/stdout.excerpt.txt) · [历史捕获日志](../kv-cache/tp4-31b-startup.log) · [长输入 Attention 启动参数](../../../kernels/attention_prefill/run_serving_compare.sh)
