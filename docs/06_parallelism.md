# 四张卡怎样分配给一条请求

31B 的一条请求先经过嵌入层，再走 60 个 Transformer 层，最后产生下一个 token。TP 在同一层内拆分计算，多个 rank 在下一步使用结果前交换部分结果。PP 把连续的层交给不同 stage，前一个 stage 把整行 hidden state 送给后一个 stage。DP 为不同请求选择不同模型副本，每个副本维护自己的 KV Cache。

## 同一层内加卡

同版 31B BF16、相同 Attention 兼容调整，相同请求长度。每轮固定输入 512、输出 128，预热后发 12 条，三轮均成功。表中是三轮吞吐的中位数。

| 并发 | TP2 输出 token/s | TP4 输出 token/s | TP4 / TP2 |
| ---: | ---: | ---: | ---: |
| 1 | 25.40 | 34.78 | 1.37× |
| 4 | 65.14 | 102.75 | 1.58× |

固定并发时，TP2 和 TP4 的前缀命中比例一致。多加两张卡的收益随并发而变，仍小于理想的 2 倍。独立的四卡 4 MiB AllReduce P50 为 410.8 μs，四卡 4 MiB All-to-All P50 为 326.7 μs。服务负载中的实际消息大小、调用次数和重叠程度决定了其中多少开销会落在关键路径上。[TP2 全部形状](../results/raw/baselines/31b-tp2/metrics.json) · [TP4 全部形状](../results/raw/baselines/31b-tp4/metrics.json) · [集合通信逐样本记录](../results/raw/baselines/collectives/metrics.json)

## 在层之间交接

当前镜像的 `Gemma4Model` 调用 `make_layers`，由 `get_pp_indices` 决定每个 stage 的起止层。31B 共 60 层，默认 PP2 每段 30 层，PP4 每段 15 层。中间 stage 从 `IntermediateTensors["hidden_states"]` 取输入；这个 revision 的 `hidden_size_per_layer_input=0`，因此不携带可选的 per-layer inputs。每个活跃 token 的 hidden 宽度为 5,376，BF16 一行 10,752 字节。[模型原始配置](../configs/models/gemma-4-31B-it/config.json)

本次 PP 测量采用 eager、BF16、4096 上下文、进程级 Triton 兼容调整。先验证 6 × 7 的答案严格为 42，然后执行 512 输入、32 输出、单并发的请求，使用固定 token ID 和独立缓存盐，一次预热、三次正式计时。表中的输出速率把首 token 等待计算在内。与上面的 TP 对照组相比，PP 的输出长度、缓存策略和执行模式均有变化，跨表比较需要重跑同一工作量。[测量入口](../benchmarks/serving/measure_pp.sh)

| 31B 布局 | TTFT P50 ms | TPOT P50 ms | 输出 token/s | 实测源 |
| --- | ---: | ---: | ---: | --- |
| PP2 | 644.41 | 98.09 | 8.69 | [逐请求结果](../results/raw/parallel/31b-pp2/probe/summary.json) |
| PP4 | 648.29 | 132.38 | 6.73 | [逐请求结果](../results/raw/parallel/31b-pp4/probe/summary.json) |

PP4 执行语义用例后，GPU 0–3 的 VRAM 已用量分别为 55.20、56.29、56.17、55.64 GiB。它包含权重、KV 池和运行时分配。PP2 的历史 `mx-smi` JSON 仅含利用率等字段；服务日志单独观测到 stage 0 加载权重占 30.41 GiB，可用 KV 预算 22.73 GiB。[PP4 单次显存读数](../results/raw/parallel/31b-pp4/gpu-memory.txt) · [PP2 启动摘录](../results/raw/parallel/31b-pp2/stdout.excerpt.txt)

### GPU 在哪些 stage 上工作

PP4 完成三次正式测量后，再打开 Kineto，发送单独一条 8-token 输入、3-token 输出请求。四个 stage 都记录到了真实的 MCCL SendRecv device kernel。按设备合并重叠的 kernel 时间区间，结果如下。[各 rank 原始 trace 的 SHA、事件分类与时长](../results/raw/parallel/31b-pp4/trace-summary.json) · [可在 Perfetto 打开的精简时间线](../results/raw/parallel/31b-pp4/trace-events.json.gz)

| PP4 stage / rank | 设备 kernel 数 | kernel 活跃时间 ms | SendRecv kernel 数 | SendRecv 活跃时间 ms |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1,036 | 37.38 | 3 | 0.05 |
| 1 | 1,077 | 42.56 | 6 | 3.83 |
| 2 | 1,030 | 39.38 | 6 | 1.87 |
| 3 | 1,110 | 44.38 | 3 | 1.05 |

头尾 stage 各接一侧，中间 stage 与两侧交接。SendRecv 在卡上运行时也可能等待对端，时长包含同步等待，无法换算为纯链路带宽。四个 stage 的活跃区间允许重叠，直接相加会重复计算。测量脚本支持用 `C500_TRACE_PP=1` 开启这次独立采样。[启动和采样脚本](../benchmarks/serving/run_pp_case.sh) · [时间线提取器](../benchmarks/serving/summarize_pp_trace.py)

## 请求怎样分给副本

26B-A4B 的两个 TP2 + EP2 独立副本分别占 GPU 0–1 和 2–3。混合 128、256、512、1,536 输入 token、固定输出 32、总并发 4。9 轮 108 条正式请求全部成功。按照轮询、最少在途请求数、最少预计在途 token 分配时，两副本合计吞吐中位数分别为 108.54、117.79、116.64 输出 token/s。轮询的第一轮出现长等待；其后两轮吞吐分别为 108.54、109.27。这里的用户侧路由可直接观察每条请求去了哪个副本。[请求调度与逐轮结果](../results/raw/baselines/replica-scheduler/)

26B 的一组原生 TP1 + DP4 + EP4 记录了四个 Attention 副本与一个跨四卡的专家组。一个请求可以由一个 DP 副本接收，但仍可能向多卡发送专家激活。该配置需要把请求分配和专家路由分别观测。[模型内专家通信](07_moe.md)
