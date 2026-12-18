# 计划第 18 节验收对照

第 9、11 项已补充 Mooncake 2P2D 的生产端滑窗优化。31B BF16、8K 输入和 128 输出下，单请求耗时降低 12.87%，四并发整波耗时降低 16.72%。两组各保留三波正式对照、双 rank 交接、逐 token 回归和离线复算。技术报告汇总了第 12 项所需的架构、性能、精度与适用范围。[技术报告](technical-report.md) · [PDF](MetaX-InferLab-technical-report.pdf) · [单请求](pd-window-stage1.md) · [四并发](pd-window-stage1-c4.md)

本轮最终一批通信测试包含 75 组集合通信、36 组定向设备拷贝、24 组 DeepEP 负载。可先看四卡实机结论，再沿下表查独立原始样本。[阶段小结](stage-summary.md) · [通信矩阵](communication.md)

四张 C500 上的服务测试使用固定 revision 的 Gemma 4 31B-it、26B-A4B-it。下表按原计划顺序列出 12 项成果及其证据。比较吞吐时应沿链接核对输入长度、并发与缓存命中率。[原验收标准](../../docs/project-plan.md#18-最终验收标准)

第 11 项另有三轮长 Prefill 优化的服务证据。全局层 8 warps 在窄 M32 基线上将 32K 整请求耗时降低 4.08%。随后滑窗 1 stage 将单并发 8K／32K 的整请求耗时分别再降 10.97%／7.94%。将该优化扩到三种混合批次后，8K 四并发整波耗时再降 9.74%，输出吞吐升 10.79%。三项比较各保留三轮正式请求及数值和质量证据。新增实验独立存档，不并入下表原有 612 条主服务记录。[全局层对照](attention-prefill.md#第三轮四卡验证8-warps-作为下一轮对照) · [单并发滑窗](window-attention.md) · [四并发混合批次](mixed-window-attention.md)

| 验收项 | 已经取得的证据 | 适用范围与待验证项 |
| --- | --- | --- |
| 1 · 硬件基线 | 枚举 4 张 C500，保存 PCI 拓扑、NUMA、驱动 3.9.35、MACA 3.8.2.6、Python 包版本及关键源码指纹。[机器清单](../../configs/hardware/c500-4x.json) · [模型文件校验](../../configs/models/verified-files.json) | 容器未暴露镜像 registry digest，部分厂商库只提供短构建号。逐卡记录可用 KV 预算、激活和 Graph。通信 buffer、workspace 尚无独立实测分项。[版本与显存](../../docs/01_hardware.md) |
| 2 · Dense 推理 | 31B BF16 的 TP2、TP4 均通过算术与地理问答。同为 512 输入、128 输出、并发 4 时，三轮聚合输出吞吐中位数为 65.14、102.75 token/s。[TP2 原始记录](../raw/baselines/31b-tp2/) · [TP4 原始记录](../raw/baselines/31b-tp4/) | 这两个服务均启用同一 512 维 Triton tile 调整。原版 Triton 启动失败，显式 Flash 后端的回答未通过验收。[Attention 对照](../../docs/04_attention.md) |
| 3 · MoE 推理 | 26B 的 TP4 + EP4 每卡 32 个本地专家。TP1 + DP4 + EP4 跑通模型内 DeepEP。TP2 + DP2 + EP4 也通过两道语义验收，512 输入、128 输出、并发 4 完成 36/36 条请求，三轮中位数 39.44 输出 token/s。[专家分片配置](../raw/baselines/26b-tp4-ep4/) · [模型内 DeepEP](../raw/baselines/26b-dp4-ep4/) · [混合 EP4 请求](../raw/parallel/26b-tp2-dp2-ep4/metrics.json) · [四个 rank 的设备 trace](../raw/moe-profile/ep4/) | DP1 的 EP4 验证了专家分片。DeepEP 的实际 dispatch/combine 需查启用跨 rank 分发的服务。改变 DP 和 Attention TP 会一起影响吞吐。[路由与通信说明](../../docs/07_moe.md) |
| 4 · KV Cache | 以实测池块复算容量；26B TP2 将每卡约 28.62 GiB 的缓存改为 E4M3，容量由 351,499 增至 703,001 token；两种整模型服务均通过固定问答的 7/8 题。另有前缀、分块和内存压力下的实机请求。[缓存估算](../../docs/03_kv_cache.md) · [整模型精度与容量](kv-dtype-serving.md) · [抢占与恢复](../../docs/03_scheduler_preemption.md) | 端点使用相同 BF16 权重。8 道题两组生成 ID 全部一致。在 16 个 WikiText-2 窗口中，FP8 的参考续文平均负对数似然增加 0.1890 nats/token。[自然语料的分块打分](wikitext-kv.md) · [前缀与分块](kv-serving.md) · [CPU 分配计时](../raw/kv-cache/block-pool.json) · [分页核对](../raw/attention/block16-dtype-events.json) |
| 5 · Hybrid Attention | 分别按滑窗与全局层的层数、KV 头、head dimension、TP 复制和滑窗长度计量。4096-token 的 26B TP4 每卡有效内容为 50 + 40 MiB。对倒序非连续页、四种块长和两种精度的 16 个 C500 用例均通过。[逐层计算](../processed/kv-cache/26B-A4B-TP4-4096.json) · [数值原件](../raw/attention/paged-kv-cases.json) | 对照覆盖这两款 Gemma 文本模型。页访问探针采用合成张量与 CPU FP32 参考，滑窗探针的窗口为 48，模型自身窗口为 1024。 |
| 6 · 两个 Kernel 专题 | RMSNorm 对照官方 mcoplib 与 TileLang。Grouped GEMM 对照官方接口、权重布局和等长专家批处理。记录了设备事件、有效带宽/算力、经验 Roofline、寄存器或启动资源，还用独立 OneFlow CPU FP32 复核数值。[算子与硬件分析](../../docs/05_kernel_optimization.md) · [原始数据](../raw/kernels-20261128/) | MCPTI 的部分计数与派生比率不足以解释周期级 stall。经验峰值来自同卡校准。等长专家测试不能代表真实路由产生的任意负载分布。[计数验证](../raw/kernels-20261128/native/evaluated.json) |
| 7 · 通信 | BF16 AllReduce 与 All-to-All 覆盖同 NUMA、跨 NUMA 和全四卡，消息量为每 rank 256 KiB、1 MiB、4 MiB。每组 3 轮、每轮 20 个正式样本。另测了 DeepEP 均衡与倾斜路由。[集合通信逐样本](../raw/baselines/collectives/metrics.json) · [DeepEP 微基准](../raw/baselines/deepep/metrics.json) | 延迟采用每次调用最慢 rank 的主机同步计时，不能直接当作模型一层通信耗时。服务内时间另有设备 trace。[模型内 MoE 事件](../../docs/07_moe_trace.md) |
| 8 · 并行策略 | Dense 实测 TP2/TP4、PP2/PP4、TP2+PP2 和原生 DP1/2/4。512:128、并发 4 下，DP1/2/4 合计输出分别为 30.69、41.21、45.95 token/s。MoE 包含 EP2、EP4 与 TP2+DP2+EP4。[并行报告](../../docs/06_parallelism.md) · [DP4 请求与单副本计数](../raw/parallel/31b-dp4/) · [PP4 四个 stage 的设备事件](../raw/parallel/31b-pp4/trace-events.json.gz) | PP 对照在 512:32、单并发下计时。31B 四副本通过串行读权重完成启动，推理时四副本同时服务。并发加载曾触发两次宿主 OOM。[MP 失败](../raw/parallel/31b-dp4-mp-load-failure/) · [uni 失败](../raw/parallel/31b-dp4-uni-load-failure/) · [成功时的加载区间](../raw/parallel/31b-dp4/load-phases/) |
| 9 · PD 分离 | Mooncake 2P2D 有生产者发送、消费者外部 KV 与零本地重算、同模型单实例对照。另在 31B NIXL 主机缓冲配置中，三轮各接收 601 个外部 token、重算 0、回复 42。保留了逐轮字节、事件耗时与废弃请求的租约回收观测。[Mooncake 收发核查](../raw/pd/dense-mooncake-audit.json) · [NIXL 逐轮指标](../raw/pd/31b-nixl-host/requests/) | NIXL GPU 直接注册配置在 UCX 传输失败。成功的主机缓冲实验同时限制 KV 池大小。带宽由连接器字节与事件时间计算，物理链路峰值需另测。[两种配置与失败记录](../../docs/08_pd_disaggregation.md) |
| 10 · A/F 静态 PoC | 四卡分成 2 个 Attention 与 2 个 FFN 设备，BF16 单层输出与同卡参考逐元素核对。两种拓扑、32/128 token 均通过。128 token、A=0/1 时同卡 1.322 ms，分离 1.864 ms，两个方向各搬运 256 KiB。[原始样本](../raw/af/bf16-t128.json) · [数据流与分段时间](../../docs/09_af_disaggregation.md) | 这是 2 专家、top-1 的合成单层。该负载分离后更慢。26B-A4B 有 128 个路由专家和 top-8 路由，整模型 A/F 延迟不能由此推算。 |
| 11 · 官方基线与优化 | 保留原版失败，使用相同输入/精度核对兼容调整。8192×2816 RMSNorm 的 mcoplib / TileLang 中位数为 167.44 / 92.92 µs。接回 26B 后固定 512 输入、8 输出，逐 token 核对通过，整请求中位数为 540.64 / 542.66 ms。[官方清单](baseline-inventory.md) · [设备测量](../raw/kernels-20261128/rms8192/measurement.json) · [整请求 A/B](../raw/kernels-20261128/gemma/request_ab.json) | 该形状的算子更快，整请求未观察到可确认的提速。原版 Triton 在 31B 服务上无法产生正确的比较基准，不计算端到端适配加速比。 |
| 12 · 架构与实验文档 | 请求执行、缓存、Attention、芯片算子、分布式部署、PD、A/F 均有专题。标准服务主表覆盖 17 组配置与负载，共 612 条正式请求。单条 31B PP4 请求有 8 输入、3 输出的真实设备时间线。[请求与设备事件](../../docs/02_vllm_architecture.md) · [性能分析](../../docs/10_performance_analysis.md) · [服务原始数据汇总](../processed/serving.csv) | HTTP 服务、离线推理、通信微基准和插桩 trace 各有不同的计时边界。正式请求时延取自关闭 profiler 的运行。用设备事件解释执行路径。 |

FP8 的后续测试已加入四组缩放对照。固定独立校准样本得到的逐层 scale，在 2,048 个相同参考位置上的 NLL 为 5.6152；原生逐 token/head 为 5.6626，BF16 为 5.5004。NIXL 的设备缓冲失败也已补查实际动态库、可见设备和 Hybrid KV 错误上报路径。更细的未测变量按原计划条目继续追踪。[缩放报告](kv-scales.md) · [NIXL 审计](nixl-transport-audit.md) · [具体实验余项](remaining-tests.md)

## 按阶段回查

下表沿用计划第 15 节的阶段编号和建议周次。实测日期、配置与样本保存在各专题所链接的运行记录中。[16 周执行路线](../../docs/project-plan.md#15-16-周详细执行路线)

| 阶段 | 计划周次 | 从哪里开始读 |
| --- | --- | --- |
| 0 · 硬件与软件 | 1 | [四卡拓扑、镜像版本与模型权重](../../docs/01_hardware.md) |
| 1 · 推理引擎架构 | 2–3 | [跟随一条请求经过引擎和四个设备 stage](../../docs/02_vllm_architecture.md) |
| 2 · 缓存与混合 Attention | 4–5 | [按层复算缓存](../../docs/03_kv_cache.md) · [Attention 后端](../../docs/04_attention.md) · [服务测量与 Graph 对照](kv-serving.md) |
| 3 · 算子 Profiling | 6–8 | [RMSNorm、Grouped GEMM、硬件计数与整请求比较](../../docs/05_kernel_optimization.md) |
| 4 · 并行与通信 | 9–11 | [TP、PP、DP 与混合布局](../../docs/06_parallelism.md) · [专家路由](../../docs/07_moe.md) · [设备上的 dispatch / combine](../../docs/07_moe_trace.md) |
| 5 · PD 分离 | 12–13 | [沿请求核对外部 KV、传输计数与回收](../../docs/08_pd_disaggregation.md) |
| 6 · A/F 分离 | 14–15 | [跟随一批激活跨卡往返并核对结果](../../docs/09_af_disaggregation.md) |
| 7 · 整合与结论 | 16 | [性能报告](../../docs/10_performance_analysis.md) · [基线清单](baseline-inventory.md) · [十个视图](figures.md) |

## 扩展范围

计划将 Qwen3.5-35B-A3B 的 Gated DeltaNet / MTP、DeepSeek-V3.2 的 DSA / MLA 列作可选扩展。本仓的模型级证据来自两份 Gemma IT 权重。这些扩展的模型部署、状态缓存性能与稀疏 Attention 吞吐仍待独立实验。[项目边界](../../docs/project-plan.md#3-模型实验矩阵)

第 18.1 节建议的十个视图已整理成两张四联机制图和两张实测图。从拓扑与缓存读到跨卡交接，再回到单卡上的 Roofline 与启动资源，每张图都可回查对应数据。[十个视图与数据来源](figures.md)
