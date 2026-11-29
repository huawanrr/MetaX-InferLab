# 31B 长上下文下的四卡 TP4 与 Mooncake 2P2D 对照

六个预设负载各完成一波热身和三波正式请求，两臂共 90 条正式请求，45 对输入哈希完全一致，每臂生成 19,584 个 token。六格的 2P2D 聚合吞吐为 TP4 的 53.6%–90.4%。在最长的 32K 输入、512 输出、四并发下，分离部署的首 token 中位数从 278.64 秒增至 537.68 秒，开始输出后的客户端 ITL P99 从 9,884.72 毫秒降到 176.47 毫秒。更均匀的流式生成与更长的首 token 等待出现在同一批请求上。[配对复算结果](../raw/pd-long-context/comparison.json)

## 同一组四张卡承担两种部署

原始记录来自四次运行，分别是完整首轮、端口预检失败、32K 单格重试和带请求日志的独立断流诊断。归档逐项列出了退出状态、指标口径及各批原件的 SHA-256。[运行与归档索引](../raw/pd-long-context/run-index.json)

Gemma 4 31B-it BF16 在 GPU 0–3 上运行一次 TP4。另一组让 GPU 0、1 各承担 Prefill TP2 的一个 rank，让 GPU 2、3 承担 Decode TP2。两个实例各自加载一份完整权重。四卡总数相同，每个请求阶段可用的计算卡数和各实例 KV 容量随部署改变。两臂都使用 eager、同一 Triton Attention 覆盖、33,280 上下文长度、最多 4 条序列、每步 2,048 个 token 的分块 Prefill。每个请求使用新的 cache salt，逐波核对三种提示来源。两臂均未显式绑核，实测 API、EngineCore 和 worker 允许 CPU 0–127、内存 NUMA 节点 0–1。[TP4 命令](../raw/pd-long-context/tp4/server/command.sh) · [Prefill 命令](../raw/pd-long-context/pd/prefill/command.sh) · [Decode 命令](../raw/pd-long-context/pd/decode/command.sh) · [进程亲和](../raw/pd-long-context/pd/process-affinity.json) · [设备拓扑](../raw/pd-long-context/pd/mx-smi-topo.txt)

从启动到健康就绪，原始 TP4 为 120 秒，原始 2P2D 含代理为 132 秒。TP4 日志中的 rank 0 加载模型用 14.81 GiB、15.53 秒。2P2D 的两个 rank 0 各用 29.08 GiB，分别耗时 22.55 与 23.69 秒，两侧同时启动。引擎报告的 KV 容量为 TP4 的 1,012,824 token 和两个 TP2 实例各 317,247 token。设备总显存读数包含权重、缓存和运行时分配。请求性能从服务就绪后开始计时。[TP4 加载与容量](../raw/pd-long-context/tp4/server/stdout.excerpt.txt) · [Prefill 加载与容量](../raw/pd-long-context/pd/prefill/stdout.excerpt.txt) · [Decode 加载与容量](../raw/pd-long-context/pd/decode/stdout.excerpt.txt) · [TP4 就绪显存](../raw/pd-long-context/tp4/ready-memory.txt) · [2P2D 就绪显存](../raw/pd-long-context/pd/ready-memory.txt)

## 六个预设负载

输入长度依次取 2,048、8,192 和 32,768 token，每档分别测 128 输出/并发 1 和 512 输出/并发 4。每格按同形状预热一波，再独立生成三个正式波次。相同部署对照按负载、阶段、波次及并发槽位核对完整输入 token 序列的 SHA-256。矩阵的 TP4、原始 PD 和只补最后一格的 PD 各在实测前回答了一次 `6 × 7`，三个原始回包均为 42，吞吐请求使用固定种子构造的 token 输入，检查 SSE 结束、token 个数和服务端来源。矩阵衡量执行性能，语义质量由独立探针校验。两种输出长度各绑定一种并发，跨格变化无法区分这两个变量的独立效应。[三个语义回包之 TP4](../raw/pd-long-context/tp4/workload/semantic.json) · [原始 PD](../raw/pd-long-context/pd/workload/semantic.json) · [重试 PD](../raw/pd-long-context/retry/pd/workload/semantic.json) · [负载生成与验收](../../distributed/pd/sweep.py) · [流式请求实现](../../benchmarks/serving/scheduler_probe.py)

TTFT 为从单条请求发出到首个生成 token 抵达的时间，TPOT 按首末 token 的间隔除以剩余 token 数。ITL 只合并能够逐 token 辨认的原始 SSE 间隔，P99 是客户端接收间隔的分位数。每波吞吐为并发请求生成 token 总数除以整波墙钟时间，表中取三个正式波次的中位数。没有采样的单卡 Attention、排队或物理链路带宽不能从这些端到端数值单独推出。

## 同一负载的首 token、流式间隔和吞吐

下表每对数字依次为 TP4 / 2P2D。两臂的 45 条正式请求均收到单 token SSE 数据块，均纳入 ITL 统计。32K 四并发每臂有 12 × 511 = 6,132 个间隔，TP4 有 90 个间隔至少 9 秒，2P2D 的最大间隔为 194.396 毫秒。

| 输入 / 输出 / 并发 | TTFT P50 秒 | TPOT P50 毫秒 | ITL P99 毫秒 | 输出 token/s | PD / TP4 吞吐 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2048 / 128 / 1 | 1.68 / 3.23 | 67.35 / 63.66 | 69.02 / 84.45 | 12.51 / 11.31 | 90.4% |
| 2048 / 512 / 4 | 5.88 / 7.99 | 68.02 / 97.18 | 117.82 / 111.14 | 50.35 / 33.05 | 65.6% |
| 8192 / 128 / 1 | 11.54 / 22.22 | 73.73 / 95.59 | 128.96 / 120.29 | 6.12 / 3.72 | 60.8% |
| 8192 / 512 / 4 | 30.56 / 55.37 | 134.54 / 120.11 | 1717.13 / 139.15 | 20.53 / 13.92 | 67.8% |
| 32768 / 128 / 1 | 109.98 / 215.24 | 134.77 / 173.06 | 141.88 / 178.68 | 1.01 / 0.54 | 53.6% |
| 32768 / 512 / 4 | 278.64 / 537.68 | 516.22 / 173.26 | 9884.72 / 176.47 | 3.75 / 2.16 | 57.6% |

32K 四并发的三个正式波次，TP4 分别耗时 545.84、545.95、546.04 秒，2P2D 为 948.19、948.36、948.24 秒。三波中，两个生产 rank 都在波次开始后约 215、430、645、859 秒完成四次交接。每个 rank 的单次发送本身仅耗约四分之一秒，交接时间点之间还包含前序排队和 Prefill 计算。现有采样无法将这两部分进一步拆开。[TP4 各请求](../raw/pd-long-context/tp4/workload/waves.jsonl) · [2P2D 长提示重试](../raw/pd-long-context/retry/pd/workload/waves.jsonl)

## 成功传输的字节与请求来源

采样器在安装版 Mooncake 实际准备传输时取得本批请求标识，并在原生 `record_transfer` 成功返回后记录描述符数量、累计字节和耗时。一条 rank 事件可能打包多个请求。每波要求两个生产 rank 均覆盖全部不同请求、两组标识一致，所有事件成功，且 Decode 的新增外部 KV 等于本波全部输入 token，本地计算及本地命中均为零。生产者新增本地计算须等于输入总数。两份 token 计数和传输字节各自取实测值。矩阵客户端保存输入内容的哈希，连接器保存匿名传输 ID 的哈希；验收在同一专属波次核对请求集合、计数和总字节。矩阵没有持久化将单条 HTTP 输入与其传输 ID 直接相连的映射。Global 与 Sliding Window 缓存布局会改变实际块数。[连接器观测器](../../distributed/pd/mooncake_events.py) · [原始发送事件](../raw/pd-long-context/pd/connector-events/)

传输耗时为生产 rank 记录的原生发送事件时长。将所有 rank 的发送字节除以所有事件耗时之和，可得到按事件耗时加权的 GiB/s。两个 rank 可以并行发送，该比值不能直接换算为链路峰值或占整波关键路径的百分比。

六格共记录 90 个成功的生产 rank 事件，发送 84.375 GiB。Decode 使用的 645,120 个外部提示 token 等于 45 个正式请求的完整输入总量，新增本地计算和本地命中均为零。按输入翻四倍，实测字节没有等比增长；每请求实际发送量来自两个 rank 的描述符字节总和。[原始前五格](../raw/pd-long-context/pd/workload/waves.jsonl) · [最后一格](../raw/pd-long-context/retry/pd/workload/waves.jsonl)

| 输入 / 输出 / 并发 | 正式请求 | Decode 外部 token | 生产者成功 rank 事件 | 每请求实际发送 GiB | 事件 P50 毫秒 | 加权 GiB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 / 128 / 1 | 3 | 6,144 | 6 | 0.93750 | 26.15 | 17.69 |
| 2048 / 512 / 4 | 12 | 24,576 | 24 | 0.93750 | 47.55 | 10.89 |
| 8192 / 128 / 1 | 3 | 24,576 | 6 | 1.40625 | 60.91 | 11.80 |
| 8192 / 512 / 4 | 12 | 98,304 | 24 | 1.40625 | 69.42 | 8.85 |
| 32768 / 128 / 1 | 3 | 98,304 | 6 | 3.28125 | 139.23 | 11.64 |
| 32768 / 512 / 4 | 12 | 393,216 | 24 | 3.28125 | 247.09 | 7.38 |

## 32K 四并发首次失败和重试

1. 非交互 SSH 最初缺少 `MACA_PATH`，CPU 导入观测器就触发 `torch/utils/cpp_extension.py` 中的 `TypeError: stat: path should be string, bytes, os.PathLike or integer, not NoneType`。在启动脚本里显式设置 MACA 工具链与动态库搜索路径后，同一导入输出 `TransferObserver`。代理脚本从已有缓存按固定 Git blob `09880a32aa3521a1f75d4c2a2a4980087d7b683e` 核验后部署。[命令、错误和环境修正](../raw/pd-long-context/launch-contract.json)
2. TP4 的客户端读超时为 600 秒，PD 开始前按长提示的预估改为 1,800 秒。这一预防调整发生在 PD 启动之前，原版代理内部使用 `httpx` 的无限等待。它们和下述连接器的 480 秒等待分别计时。[TP4 客户端参数](../raw/pd-long-context/tp4/workload/manifest.json) · [PD 客户端参数](../raw/pd-long-context/pd/workload/manifest.json) · [各臂执行源码](../raw/pd-long-context/arm-source/)
3. 原始 PD 的前五格完成。32K 四并发第一次预热时，四个请求中两个先完成交接，另两个在两个生产 rank 都触发 `Timeout waiting for P side ready`，两个 Decode rank 随后各记录两次拉取失败。驱动保全状态时 Prefill 队列已清空，Decode 仍有两条等待请求。复核命令行、启动身份、父进程和日志文件后，驱动向本轮挂起的客户端发送 TERM。退出码 143 对应人为结束观察，故障源于连接器原生 480 秒等待，客户端没有自然触发其 1,800 秒读超时。失败波没有整波流式结果，单独归档且不纳入比较。[原生日志与状态](../raw/pd-long-context/pd/native-timeout-warmup.json) · [终止记录](../raw/pd-long-context/pd/termination.json) · [失败消息到调度器的源码审计](mooncake-failure.md)
4. 首次准备重开服务时，8010/8020 暂时拒绝裸 `bind()`，驱动在启动前退出。释放报告没有监听者，带 `SO_REUSEADDR` 的 `bind` 加 `listen` 当时即可成功，稍后裸绑定亦恢复，与端口短时复用条件相符。把启动前检查改成与服务一致的地址复用和监听检查，再用新目录重开。强制占用中的监听端口仍会被拒绝。[首次重试状态与现场](../raw/pd-long-context/port-precheck-attempt/) · [端口检查源码](../../scripts/start_pd.sh)
5. 最后一次只运行相同输入、输出和并发的 32K 负载。两个实例使用安装版原生配置 `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=1800`，客户端仍为 1,800 秒。启动命令及两个 API 的初始进程环境均显示 `1800`。EngineCore 与四个 TP worker 的 `/proc/PID/environ` 开头各有 799 个零字节，重命名后的该窗口无法直接读取它们所用的数值。该改动只延长原生等待，没有修改连接器的 `FINISH.err_reqs` 传播路径。[重试实际命令](../raw/pd-long-context/retry/continue_after_cleanup.sh) · [配置可见范围与安装源码](../raw/pd-long-context/retry/pd/native-timeout-provenance.json)

## 复现与复算

在同版四卡镜像、已核对的冻结权重及仓库根目录下，下面的命令用新输出目录从头测六格，原生连接器等待从启动时即设为 1,800 秒。历史前五格采用原生默认 480 秒，保存在各臂执行快照。服务脚本按绝对源码目录生成和校验本镜像所需的 Attention 覆盖文件。每次 PD 矩阵后另做一次 60 秒断流观察，矩阵和取消探针有各自的状态文件。[运行入口](../../distributed/pd/run_sweep.sh) · [取消与后续请求](pd-active-cancel.md)

```bash
cd /data/MetaX-InferLab/repo
run=$(mktemp -d /data/MetaX-InferLab/runs/31b-long-pd-repro-XXXXXX)
export C500_PD_CASES='2048:128:1 2048:512:4 8192:128:1 8192:512:4 32768:128:1 32768:512:4'
export C500_PD_REPEATS=3 VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=1800
bash distributed/pd/run_sweep.sh "$run" all
```

从已归档原件复算六格时，验证程序保留原始 PD 的前五格，最后一格须提供完整的热身与三个正式波次。它核对两臂全部输入哈希并逐格列出来源。下列用法打印 JSON，可与仓库归档比较。

```bash
python distributed/pd/compare_sweep.py results/raw/pd-long-context \
  --pd-retry results/raw/pd-long-context/retry/pd/workload
```
