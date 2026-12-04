# 31B 四并发的滑窗 Attention

在四张 C500 上，31B BF16 TP4 服务将三类混合批次的滑窗 Prefill 改为 1 stage 后，8K 输入、128 输出、并发 4 的整波耗时降低 **9.74%**，输出吞吐提升 **10.79%**。16 对性能输出以及固定问答、四篇自然文本的参考分数和生成结果全部一致。该配置可作为本次已测四并发负载的基线。[服务独立复算](../processed/c4-mixed-serving.json)

## 从单请求到四个请求

上一轮已采用 `window_stage1_q2048`，在完整 2,048-token 滑窗分块上把 H256 kernel 从 3 个流水级降为 1 个。31B TP4 的 8K 和 32K 单请求均有实测收益。四个请求同时到达时，vLLM 可以用同一个分块预算处理一段长 Prefill 和已经进入 Decode 的短查询，原守卫要求单序列，因而没有覆盖这些批次。[单请求基线](window-attention.md)

在四卡上发送四条 8,192 输入、128 输出的请求。后置观测波中，每张卡记录到 17 次完整 Prefill 调度，每次经过 50 个 H256 滑窗层和 10 个 H512 全局层。850 次 H256 调用中，200 次命中已有的 1-stage 分支。另有 500 次集中在三种几何，即一个 2,047、2,046 或 2,045-token Prefill 分块，分别与一、二、三个单 token 查询同批执行。其他 150 次来自三个尾块。该采样保存了实际调用与每种几何第一次出现时的 query 长度，耗时属于诊断波。[四 rank 原始调用与复算](../raw/attention-prefill/c4-stage1-probe/README.md)

`mixed_window_stage1_q2048` 只扩大上述三种几何的命中范围。总 Q 为 2,048，序列数为 2–4，最长查询为 `2049 − 序列数`。原生 BF16 类型、H256、1,024-token 因果滑窗、交错 KV 布局和 4 warps 都沿用原分支的条件。三类尾块、纯 Decode、全局 Attention 和已采用的单请求分支走原来的路径。[生成器及完整守卫](../../kernels/attention_prefill/mixed_prepare.py)

## 单卡数值和计时

121 个 CPU 用例核对了分派、grid 及 launch 参数。单卡再覆盖 9 个目标用例和 11 个回退，含长 Prefill 在批次中的各个位置、窗口边界、真实尾块和 3D Decode。20 组设备用例通过 FP32 参考，83,945,472 个 BF16 输出位置逐位一致。三轮交错计时中，9 个目标的 GPU event 耗时降低 **40.61%–42.29%**。例如查询长度为 `[1, 1, 2045, 1]`、KV 长度为 `[8193, 8194, 8189, 8196]` 的用例，从 25.268 ms 降至 14.582 ms。动态共享内存从每线程块 58,368 B 降到 25,600 B。[设备微测、失败原件与复算](../raw/attention-prefill/c4-mixed-micro/README.md)

## 四卡服务对照

比较 31B BF16 TP4 编译态的两份模块，每卡固定 36 GiB KV，观测到 58,982 个块。两臂都使用 2,048-token 批次预算，四请求齐发，每条 8,192 输入、128 输出。各做一波预热、三波正式测量，配对使用相同输入、独立缓存盐。计时完成后再做八题固定问答和四篇自然文本的并发质量检查。先运行原基线，再独立启动候选，两臂各一次启动。[服务入口](../../kernels/attention_prefill/run_mixed_serving.sh)

| 三轮正式测试 | 原滑窗 stage 1 | 加入混合批次 | 变化 |
| --- | ---: | ---: | ---: |
| 四条请求全部完成 | 55.031 s | 49.672 s | −9.74% |
| 每波输出吞吐 | 9.304 token/s | 10.308 token/s | +10.79% |
| 每波首 token 中位耗时 | 27.256 s | 24.375 s | −10.57% |
| 每波最晚首 token | 43.135 s | 37.758 s | −12.47% |
| 每波后续 token 的平均间隔中位数 | 215.20 ms | 195.69 ms | −9.07% |

每项先按一波请求统计，再取三波中位数。整波时间从四线程同时出发算到全部客户端完成响应解析与原件落盘，输出吞吐为 512 个生成 token 除以此用时。后续 token 间隔包含并发请求的排程等待。三波候选整波时间为 49.702、49.649、49.672 秒，三波原基线为 55.058、54.998、55.031 秒。每波最早首 token 的中位数仍约 8.3 秒，改善集中在后发请求。16 对性能输出，包括四对预热，token ID 和文本全部相同。

固定八题两臂同为 7/8，八份生成与 220 个参考位置的分数逐项一致。另将四篇 WikiText 文章的固定 4,096-token 窗口同时发送，核对 1,024 个指定位置的 NLL 和四段各 64 token 的贪心续写。两臂 NLL 均为 7.253620 nats/token，逐位置差异为零，续写也逐 token 一致。四份 KV 快照的池容量一致，抢占为零。[四卡服务原件与质量账本](../raw/attention-prefill/c4-mixed-serving/README.md)

长文观测波中，两臂每个 rank 均经过 9 个 Prefill 调度步骤，记录 540 次 Attention 调用。其中每个 rank 有 200 次 H256 调用命中目标批次，实际编译键由 `4b50cb70…` 改为 `4df4c60e…`，与单卡微测的两份编译键一致。可配对的非目标特化编译配置相同。两臂都已回收四卡和测试端口。服务对照各启动一次，先后顺序和运行时变化仍可能影响结果。当前范围是固定四并发 8K 请求，32K 四并发以及不同到达节奏需要另测。

在本机 C500 环境的仓库根目录运行以下命令。长文样本沿用上一轮冻结文件。[样本生成源与命令](../raw/attention-prefill/serving-warps8-q2048/README.md)

```bash
scratch=$(mktemp -d /data/MetaX-InferLab/runs/c4-mixed-replay-XXXXXX)
samples=/data/MetaX-InferLab/runs/window-stage1-serving-bFkpLH/run/long-quality-samples.json
bash kernels/attention_prefill/run_mixed_serving.sh "$scratch/run" "$samples"
```
