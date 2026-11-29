# 四张卡怎样分配给一条请求

31B 的一条请求先经过嵌入层，再走 60 个 Transformer 层，最后产生下一个 token。TP 在同一层内拆分计算，多个 rank 在下一步使用结果前交换部分结果。PP 把连续的层交给不同 stage，前一个 stage 把整行 hidden state 送给后一个 stage。DP 为不同请求选择不同模型副本，每个副本维护自己的 KV Cache。

## 同一层内加卡

同版 31B BF16、相同 Attention 兼容调整，相同请求长度。每轮固定输入 512、输出 128，预热后发 12 条，三轮均成功。表中是三轮吞吐的中位数。

| 并发 | TP2 输出 token/s | TP4 输出 token/s | TP4 / TP2 |
| ---: | ---: | ---: | ---: |
| 1 | 25.40 | 34.78 | 1.37× |
| 4 | 65.14 | 102.75 | 1.58× |

固定并发时，TP2 和 TP4 的前缀命中比例一致。多加两张卡的收益随并发而变，仍小于理想的 2 倍。独立的四卡 4 MiB AllReduce P50 为 410.8 μs，四卡 4 MiB All-to-All P50 为 326.7 μs。服务负载中的实际消息大小、调用次数和重叠程度决定了其中多少开销会落在关键路径上。[TP2 全部形状](../results/raw/baselines/31b-tp2/metrics.json) · [TP4 全部形状](../results/raw/baselines/31b-tp4/metrics.json) · [集合通信逐样本记录](../results/raw/baselines/collectives/metrics.json)

另做的 TP2 卡对实验保持相同服务参数，比较两组同 NUMA 与两组跨 NUMA 映射。512/8K 输入、128 输出、并发 1 的三轮结果中，跨 NUMA 的整请求耗时相对变化为 −0.066% / +0.137%。这次部署观测没有形成换卡优化依据；实际线程亲和、首臂较小的自动 KV 预算及编译缓存差异见[完整卡对报告](../results/reports/tp2-topology.md)。

## 在层之间交接

当前镜像的 `Gemma4Model` 调用 `make_layers`，由 `get_pp_indices` 决定每个 stage 的起止层。31B 共 60 层，默认 PP2 每段 30 层，PP4 每段 15 层。中间 stage 从 `IntermediateTensors["hidden_states"]` 取输入；这个 revision 的 `hidden_size_per_layer_input=0`，因此不携带可选的 per-layer inputs。每个活跃 token 的 hidden 宽度为 5,376，BF16 一行 10,752 字节。[模型原始配置](../configs/models/gemma-4-31B-it/config.json)

本次 PP 测量采用 eager、BF16、4096 上下文、进程级 Triton 兼容调整。先验证 6 × 7 的答案严格为 42，然后执行 512 输入、32 输出、单并发的请求，使用固定 token ID 和独立缓存盐，一次预热、三次正式计时。表中的输出速率把首 token 等待计算在内。与上面的 TP 对照组相比，PP 的输出长度、缓存策略和执行模式均有变化，跨表比较需要重跑同一工作量。[测量入口](../benchmarks/serving/measure_pp.sh)

| 31B 布局 | TTFT P50 ms | TPOT P50 ms | 输出 token/s | 实测源 |
| --- | ---: | ---: | ---: | --- |
| PP2 | 644.41 | 98.09 | 8.69 | [逐请求结果](../results/raw/parallel/31b-pp2/probe/summary.json) |
| PP4 | 648.29 | 132.38 | 6.73 | [逐请求结果](../results/raw/parallel/31b-pp4/probe/summary.json) |
| TP2 + PP2 | 369.07 | 112.59 | 8.29 | [逐请求结果](../results/raw/parallel/31b-tp2-pp2/probe/summary.json) |

PP4 执行语义用例后，GPU 0–3 的 VRAM 已用量分别为 55.20、56.29、56.17、55.64 GiB。它包含权重、KV 池和运行时分配。PP2 的历史 `mx-smi` JSON 仅含利用率等字段；服务日志单独观测到 stage 0 加载权重占 30.41 GiB，可用 KV 预算 22.73 GiB。[PP4 单次显存读数](../results/raw/parallel/31b-pp4/gpu-memory.txt) · [PP2 启动摘录](../results/raw/parallel/31b-pp2/stdout.excerpt.txt)

三种部署实际使用的 512 个输入 ID 完全一致，均通过一次已知答案验收和全部流式请求。固定四卡时，把 4 个 stage 改为 2 个 stage、每个 stage 内两卡 TP，首 token 中位等待从 648.29 降至 369.07 ms，输出速率从 6.73 升到 8.29 token/s。混合布局的 GPU 0–3 同时点已用显存为 55.43、55.43、56.45、56.45 GiB。三条单并发请求主要反映该形状下的延迟，高并发下的流水利用率还需要另一组测试。[混合并行启动命令](../results/raw/parallel/31b-tp2-pp2/command.sh) · [显存原始记录](../results/raw/parallel/31b-tp2-pp2/gpu-memory.txt)

### GPU 在哪些 stage 上工作

PP4 完成三次正式测量后，再打开 Kineto，发送单独一条 8-token 输入、3-token 输出请求。四个 stage 都记录到了真实的 MCCL SendRecv device kernel。按设备合并重叠的 kernel 时间区间，结果如下。[各 rank 原始 trace 的 SHA、事件分类与时长](../results/raw/parallel/31b-pp4/trace-summary.json) · [可在 Perfetto 打开的精简时间线](../results/raw/parallel/31b-pp4/trace-events.json.gz)

| PP4 stage / rank | 设备 kernel 数 | kernel 活跃时间 ms | SendRecv kernel 数 | SendRecv 活跃时间 ms |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1,036 | 37.38 | 3 | 0.05 |
| 1 | 1,077 | 42.56 | 6 | 3.83 |
| 2 | 1,030 | 39.38 | 6 | 1.87 |
| 3 | 1,110 | 44.38 | 3 | 1.05 |

头尾 stage 各接一侧，中间 stage 与两侧交接。SendRecv 在卡上运行时也可能等待对端，时长包含同步等待，无法换算为纯链路带宽。四个 stage 的活跃区间允许重叠，直接相加会重复计算。测量脚本支持用 `C500_TRACE_PP=1` 开启这次独立采样。[启动和采样脚本](../benchmarks/serving/run_pp_case.sh) · [时间线提取器](../benchmarks/serving/summarize_pp_trace.py)

同一个 8:3 诊断请求在 TP2 + PP2 上同时留下层内和层间通信记录。按 rank 0–3，命名为 `mcclKernel_AllReduce` 的设备 kernel 分别出现 183、183、180、180 次，`mcclKernel_SendRecv` 各 3 次。rank 2 和 3 还各有 3 个 AllGather kernel。四卡 kernel 活跃时间分别为 128.40、49.87、311.99、58.10 ms。仅 rank 2 的 AllReduce 总时长就有 247.63 ms，而同一 stage 的 rank 3 为 3.36 ms。这些时长可能包含等待对端和采样开销；启用 profiler 的单次时长无法代表表中三条无采样请求的典型表现。[混合部署各 rank 摘录](../results/raw/parallel/31b-tp2-pp2/trace-summary.json) · [逐 kernel 时间线](../results/raw/parallel/31b-tp2-pp2/trace-events.json.gz)

## 请求怎样分给副本

### 31B Dense 的原生数据并行

固定 BF16、TP1、eager、显存预算 0.97、上下文上限 4,096，使用 vLLM 的一个 API 前端。每轮执行 2 条预热，再以总并发 4 发送 12 条正式请求，每条输入 512、输出 128 token。三轮采用相同的三组种子。表中输出速率为所有副本合计，延迟先在每轮求相应分位数，再取三轮中位数。

| 副本数 | 输出 token/s | TTFT P50 / P99 ms | TPOT P50 ms | 端到端 P99 ms |
| ---: | ---: | ---: | ---: | ---: |
| [1](../results/raw/parallel/31b-dp1/metrics.json) | 30.69 | 2,299.22 / 2,545.07 | 112.72 | 16,861.38 |
| [2](../results/raw/parallel/31b-dp2/metrics.json) | 41.21 | 779.46 / 1,350.08 | 89.95 | 13,181.06 |
| [4](../results/raw/parallel/31b-dp4/metrics.json) | 45.95 | 671.05 / 1,291.09 | 67.03 | 12,216.94 |

每轮服务端计数包含两条预热，共 14 条请求、7,168 个输入、1,792 个输出。单副本每轮完整处理 14 条，前缀命中 960 个 token。双副本第 2、3 轮各接 7 条，各轮合计前缀命中 480 个 token。双副本第 1 轮的原始起始快照缺失，无法恢复那一轮各副本的差值。三轮客户端结果都保留；该项缺失只影响按副本的第 1 轮服务端分解。单卡、双卡测量时机器上的其他 GPU 有独立工作，主机共享资源对耗时的影响未单独控制。[单副本计数](../results/raw/parallel/31b-dp1/replica-counters.json) · [双副本计数](../results/raw/parallel/31b-dp2/replica-counters.json)

四副本的三轮，四个 rank 的成功请求数分别为 **2/3/4/5、4/4/3/3、2/3/4/5**，每轮前缀命中均为零。三轮输出速率分别为 45.68、55.57、45.95 token/s。对这组固定总并发 4 的请求，四副本总吞吐中位数是单副本的 1.50 倍、双副本的 1.11 倍。每副本的实际批量、缓存复用以及执行器布局都随配置改变，测试也没有探索更高总并发的饱和吞吐。[四副本计数](../results/raw/parallel/31b-dp4/replica-counters.json) · [逐轮客户端明细](../results/raw/parallel/31b-dp4/bench/)

31B 的一份 BF16 权重在每个副本占 57.82 GiB。扩大到四副本时，还要控制 **192 GiB 主机内存**的瞬时需求。默认 MP 并发加载时，四卡分别已分配约 62,320 MiB，服务仍在权重读取阶段；容器的 `oom_kill` 从 0 增到 1。换用每个 engine 进程内直接驱动单 GPU 的 `uni` 执行器后，四个 EngineCore 各自绑定一卡，主机可用内存增多，启动期间仍再次触发主机 OOM。两次都未开始正式服务压测。[默认 MP 启动记录](../results/raw/parallel/31b-dp4-mp-load-failure/) · [uni 并行加载记录](../results/raw/parallel/31b-dp4-uni-load-failure/)

第三次保留 `uni`，在本次实验进程内给标准 `DefaultModelLoader.load_weights` 增加文件锁，依次读取权重。GPU 3、0、2、1 先后进入，四个加载区间没有重叠，分别耗时 51.91、34.66、41.39、35.79 秒。四个 engine 启动后同时接受请求；锁的作用范围只覆盖启动期间的权重读取与随后的设备同步。启动至就绪 248 秒，宿主的 OOM 次数保持 2；此配置通过两个已知答案。用同一镜像复现时，从仓库根目录执行下列命令，已有的 Attention 兼容模块需先按首页方法生成。[加载锁源码](../benchmarks/serving/serialize_dense_load.py) · [启动入口](../benchmarks/serving/run_native.sh)

约每 5 秒一次的宿主内存采样，最高记录为 141.02 GiB。四卡设备显存采样峰值依次为 63,718、63,718、63,720、63,720 MiB。权重加载完成后的服务仍然采用四个独立 KV 池。每个正式请求的长度与客户端清单一致，全部 36 条完成。[四卡逐次持锁时间与内存](../results/raw/parallel/31b-dp4/load-phases/) · [cgroup 全程采样](../results/raw/parallel/31b-dp4/host-memory.txt) · [服务启动后 GPU 与 KV 读数](../results/raw/parallel/31b-dp4/metrics.json)

```bash
mkdir -p results/reruns
run=$(mktemp -d "$PWD/results/reruns/31b-dp4-XXXXXXXX")
bash benchmarks/serving/run_native.sh dp4-uni-serial "$run"
```

### 26B MoE 的副本与专家分片

26B-A4B 的两个 TP2 + EP2 独立副本分别占 GPU 0–1 和 2–3。混合 128、256、512、1,536 输入 token、固定输出 32、总并发 4。9 轮 108 条正式请求全部成功。按照轮询、最少在途请求数、最少预计在途 token 分配时，两副本合计吞吐中位数分别为 108.54、117.79、116.64 输出 token/s。轮询的第一轮出现长等待；其后两轮吞吐分别为 108.54、109.27。这里的用户侧路由可直接观察每条请求去了哪个副本。[请求调度与逐轮结果](../results/raw/baselines/replica-scheduler/)

26B 的一组原生 TP1 + DP4 + EP4 记录了四个 Attention 副本与一个跨四卡的专家组。一个请求可以由一个 DP 副本接收，但仍可能向多卡发送专家激活。该配置需要把请求分配和专家路由分别观测。[模型内专家通信](07_moe.md)

### PP2 改变分层的实测

31B 另比较了 30+30 与 36+24 层，两组都从 worker 核实层区间，固定输入、每卡 KV 预算和 128-token 输出。独占对照覆盖 512/2048 输入、并发 1/4，各形状一波预热和三波正式请求。36+24 在 512 四并发下吞吐较高，在 2048 四并发下较低。均分方案的两次运行也出现明显并发差异。专题记录了实际分配、零抢占计数、KV 使用率峰值、全部逐波时延和第一次运行的资源重叠条件。[PP 分层报告与复现](../results/reports/pp-partition.md)
