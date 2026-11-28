# 计划第 18 节验收对照

四张 C500 上的服务测试使用固定 revision 的 Gemma 4 31B-it、26B-A4B-it。下表按原计划顺序列出 12 项成果及其证据。比较吞吐时应沿链接核对输入长度、并发与缓存命中率。[原验收标准](../../docs/project-plan.md#18-最终验收标准)

| 验收项 | 已经取得的证据 | 适用范围与待验证项 |
| --- | --- | --- |
| 1 · 硬件基线 | 枚举 4 张 C500，保存 PCI 拓扑、NUMA、驱动 3.9.35、MACA 3.8.2.6、Python 包版本及关键源码指纹。[机器清单](../../configs/hardware/c500-4x.json) · [模型文件校验](../../configs/models/verified-files.json) | 容器未暴露镜像 registry digest，部分厂商库只提供短构建号。逐卡记录可用 KV 预算、激活和 Graph。通信 buffer、workspace 尚无独立实测分项。[版本与显存](../../docs/01_hardware.md) |
| 2 · Dense 推理 | 31B BF16 的 TP2、TP4 均通过算术与地理问答。同为 512 输入、128 输出、并发 4 时，三轮聚合输出吞吐中位数为 65.14、102.75 token/s。[TP2 原始记录](../raw/baselines/31b-tp2/) · [TP4 原始记录](../raw/baselines/31b-tp4/) | 这两个服务均启用同一 512 维 Triton tile 调整。原版 Triton 启动失败，显式 Flash 后端的回答未通过验收。[Attention 对照](../../docs/04_attention.md) |
| 3 · MoE 推理 | 26B 的 TP4 + EP4 每卡 32 个本地专家。进一步用 TP1 + DP4 + EP4 跑通模型内 DeepEP，保存实际后端及三轮请求。[专家分片配置](../raw/baselines/26b-tp4-ep4/) · [模型内 DeepEP](../raw/baselines/26b-dp4-ep4/) | DP1 的 EP4 验证了专家分片。DeepEP 的实际 dispatch/combine 需查启用跨 rank 分发的服务。改变 DP 和 Attention TP 会一起影响吞吐。[路由与通信说明](../../docs/07_moe.md) |
| 4 · KV Cache | 以实测池块数和固定模型配置复算七组引擎容量。31B TP2 / TP4 分别为 68,207 / 228,978 token。相同 1536-token 提示的 Prefix on/off 对照中，TTFT 中位数为 88.46 / 520.25 ms。[估算与日志](../../docs/03_kv_cache.md) · [72 条正式请求对照](kv-serving.md) | 有效 K/V、准入上界及整池容量分别核对。FP8 E4M3FN 已通过独立分页 kernel 数值检查，整模型 FP8 服务质量和吞吐尚待测量。 |
| 5 · Hybrid Attention | 分别按滑窗与全局层的层数、KV 头、head dimension、TP 复制和滑窗长度计量。4096-token 的 26B TP4 每卡有效内容为 50 + 40 MiB。对倒序非连续页、四种块长和两种精度的 16 个 C500 用例均通过。[逐层计算](../processed/kv-cache/26B-A4B-TP4-4096.json) · [数值原件](../raw/attention/paged-kv-cases.json) | 对照覆盖这两款 Gemma 文本模型。页访问探针采用合成张量与 CPU FP32 参考，滑窗探针的窗口为 48，模型自身窗口为 1024。 |
| 6 · 两个 Kernel 专题 | RMSNorm 对照官方 mcoplib 与 TileLang。Grouped GEMM 对照官方接口、权重布局和等长专家批处理。记录了设备事件、有效带宽/算力、经验 Roofline、寄存器或启动资源，还用独立 OneFlow CPU FP32 复核数值。[算子与硬件分析](../../docs/05_kernel_optimization.md) · [原始数据](../raw/kernels-20261128/) | MCPTI 的部分计数与派生比率不足以解释周期级 stall。经验峰值来自同卡校准。等长专家测试不能代表真实路由产生的任意负载分布。[计数验证](../raw/kernels-20261128/native/evaluated.json) |
| 7 · 通信 | BF16 AllReduce 与 All-to-All 覆盖同 NUMA、跨 NUMA 和全四卡，消息量为每 rank 256 KiB、1 MiB、4 MiB。每组 3 轮、每轮 20 个正式样本。另测了 DeepEP 均衡与倾斜路由。[集合通信逐样本](../raw/baselines/collectives/metrics.json) · [DeepEP 微基准](../raw/baselines/deepep/metrics.json) | 延迟采用每次调用最慢 rank 的主机同步计时，不能直接当作模型一层通信耗时。服务内时间另有设备 trace。[模型内 MoE 事件](../../docs/07_moe_trace.md) |
| 8 · 并行策略 | Dense 已有 TP2/TP4、PP2/PP4、TP2+PP2、原生 DP1/DP2 服务。MoE 已有 EP2、EP4 专家分片和 DeepEP 配置。PP4 的四个 stage 都留有 MCCL SendRecv 设备事件。[并行报告](../../docs/06_parallelism.md) · [配置与运行目录](../raw/parallel/) · [PP4 时间线](../raw/parallel/31b-pp4/trace-events.json.gz) | TP 主表为重复压测。PP 为相同 512:32、单并发的流式请求。两种结果各自比较。首个 31B DP4 多进程加载失败保留了诊断。[DP4 首次启动记录](../raw/parallel/31b-dp4-mp-load-failure/) |
| 9 · PD 分离 | Mooncake 2P2D 有生产者发送、消费者外部 KV 与零本地重算、同模型单实例对照。另在 31B NIXL 主机缓冲配置中，三轮各接收 601 个外部 token、重算 0、回复 42。保留了逐轮字节、事件耗时与废弃请求的租约回收观测。[Mooncake 收发核查](../raw/pd/dense-mooncake-audit.json) · [NIXL 逐轮指标](../raw/pd/31b-nixl-host/requests/) | NIXL GPU 直接注册配置在 UCX 传输失败。成功的主机缓冲实验同时限制 KV 池大小。带宽由连接器字节与事件时间计算，物理链路峰值需另测。[两种配置与失败记录](../../docs/08_pd_disaggregation.md) |
| 10 · A/F 静态 PoC | 四卡分成 2 个 Attention 与 2 个 FFN 设备，BF16 单层输出与同卡参考逐元素核对。两种拓扑、32/128 token 均通过。128 token、A=0/1 时同卡 1.322 ms，分离 1.864 ms，两个方向各搬运 256 KiB。[原始样本](../raw/af/bf16-t128.json) · [数据流与分段时间](../../docs/09_af_disaggregation.md) | 这是 2 专家、top-1 的合成单层。该负载分离后更慢。26B-A4B 有 128 个路由专家和 top-8 路由，整模型 A/F 延迟不能由此推算。 |
| 11 · 官方基线与优化 | 保留原版失败，使用相同输入/精度核对兼容调整。8192×2816 RMSNorm 的 mcoplib / TileLang 中位数为 167.44 / 92.92 µs。接回 26B 后固定 512 输入、8 输出，逐 token 核对通过，整请求中位数为 540.64 / 542.66 ms。[官方清单](baseline-inventory.md) · [设备测量](../raw/kernels-20261128/rms8192/measurement.json) · [整请求 A/B](../raw/kernels-20261128/gemma/request_ab.json) | 该形状的算子更快，整请求未观察到可确认的提速。原版 Triton 在 31B 服务上无法产生正确的比较基准，不计算端到端适配加速比。 |
| 12 · 架构与实验文档 | 请求执行、缓存、Attention、芯片算子、分布式部署、PD、A/F 均有专题。性能报告说明不同测量窗口。单条 31B PP4 请求有 8 输入、3 输出的真实设备时间线。[请求与设备事件](../../docs/02_vllm_architecture.md) · [性能分析](../../docs/10_performance_analysis.md) · [服务原始数据汇总](../processed/serving.csv) | HTTP 服务、离线推理、通信微基准和插桩 trace 各有不同的计时边界。正式请求时延取自关闭 profiler 的运行。用设备事件解释执行路径。 |

### 扩展范围

计划将 Qwen3.5-35B-A3B 的 Gated DeltaNet / MTP、DeepSeek-V3.2 的 DSA / MLA 列作可选扩展。本仓的模型级证据来自两份 Gemma IT 权重。这些扩展的模型部署、状态缓存性能与稀疏 Attention 吞吐仍待独立实验。[项目边界](../../docs/project-plan.md#3-模型实验矩阵)

第 18.1 节建议的十个视图已整理成两张四联机制图和两张实测图。从拓扑与缓存读到跨卡交接，再回到单卡上的 Roofline 与启动资源，每张图都可回查对应数据。[十个视图与数据来源](figures.md)
