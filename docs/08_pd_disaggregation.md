# Decode 实际读到了多少远端 KV

四张 C500 分成两个 TP2 实例。GPU 0、1 上的 Prefill 计算提示词的 KV，GPU 2、3 上的 Decode 接续生成。两侧加载相同模型的各自一份权重。历史实验使用本机 MooncakeConnector，启动配置指定 TCP。本文从两端服务的原始计数和客户端结果重新核验了 31B Dense、26B-A4B MoE 两组记录。

## 沿请求查三处证据

1. 客户端通过代理得到语义验收答案，之后跑固定 512 输入、128 输出的三轮测试。每轮先预热两次，再发 12 条正式请求。每个模型 36 个正式请求全部成功。
2. Prefill 的连接器打印每个窗口成功传输了几次、每次平均传了多少数据。rank 和请求的数量关系随缓存块而变，因此用成功的传输事件核对生产端行为。
3. Decode 的 `vllm:prompt_tokens_by_source_total` 给出接收后的实际用途。对每轮同一计数器取前后差，可以区分本地重算、本地命中与外部 KV。原始摘录附有来源快照的 SHA-256。[Dense 三轮计数与发送窗口](../results/raw/pd/dense-mooncake-audit.json) · [MoE 三轮计数与发送窗口](../results/raw/pd/moe-mooncake-audit.json)

| 每轮 7,168 个提示 token，含预热 | Prefill 本地计算 | Prefill 本地命中 | Decode 外部 KV | Decode 本地命中 | Decode 本地计算 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 31B Dense，并发 1 | 6,208 | 960 | 6,208 | 960 | 0 |
| 26B-A4B，并发 4 | 6,208 | 960 | 6,688 | 480 | 0 |

两种模型各自的三轮计数均与表中一致。MoE 的 Decode 从远端取得 6,688 个 token，其中可能包含 Prefill 本地已缓存的块。生产端本次新计算量与消费端取得的外部 token 数各有独立口径。单个请求的块级传输时刻尚未采集。

| 完整 Prefill 日志窗口，含语义探针与预热 | 窗口数 | 成功 rank 事件 | 合计 MiB | 每事件均值 ms | 累计字节 / 累计事件耗时 GiB/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 31B Dense | 25 | 92 | 16,585.00 | 10.60 | 16.61 |
| 26B-A4B | 8 | 82 | 4,389.99 | 5.56 | 9.40 |

每个窗口先将事件数乘以平均传输量、平均耗时，再分别求和。源日志保留有限小数，因此合计为近似值。31B 若仅取历史报告从 00:27:04 开始的窗口，得到 88 个事件、16,060 MiB、16.72 GiB/s。这里同时保留两套窗口边界，便于复算。这个速率反映连接器事件的处理量，跨 NUMA 物理链路带宽仍需链路级观测。

## 同样四张卡的部署对照

| 模型与并发 | TP4 输出 token/s | 两卡 Prefill + 两卡 Decode 输出 token/s | TTFT P50（毫秒，TP4 → 分离） |
| --- | ---: | ---: | ---: |
| 31B Dense，并发 1 | 34.78 | 24.87 | 251 → 461 |
| 26B-A4B，并发 4 | 215.16 | 164.12 | 289.56 → 279.66 |

表中为三轮指标的中位数。26B 的首 token 中位数减少约 10 ms，尾部变长，TTFT P99 从 293.07 ms 增至 507.70 ms。两端分别分到两张卡，每个实例的计算宽度、缓存条件和通信方式随部署一起改变。[31B 原始基线](../results/raw/baselines/31b-pd/) · [26B 原始基线](../results/raw/baselines/26b-pd/)

复核器要求每轮服务计数之和在两端一致、Decode 的本地重算增量为零、外部 KV 增量为正，同时检查发送端成功事件和客户端完成数。原始目录下需要两个端点的 Prometheus 快照、三轮压测 JSON，以及 Prefill 的 stdout 日志。[计数复核脚本](../distributed/pd/audit_transfer.py)

## 31B 长提示与四并发

将输入扩展到 2K、8K、32K，每档分别测 128 输出/并发 1 和 512 输出/并发 4，同一组四卡的 TP4 和 2P2D 共跑 90 个正式请求。最长四并发时，2P2D 的首 token P50 从 TP4 的 278.64 秒延长至 537.68 秒，但开始生成后的 ITL P99 从 9.885 秒降至 0.176 秒。每个 32K 请求实际传输 3.28125 GiB。两个生产 rank 的三波交接都依次出现在约 215、430、645、859 秒。默认连接器等待 480 秒时，最后两条在交接前失败，将等待调为 1,800 秒后，原负载的预热和三个正式波次全部通过。[六格吞吐、时延与传输字节](../results/reports/pd-long-context.md) · [错误传播到调度器的边界](../results/reports/mooncake-failure.md)

另对代理执行生成中途主动断流。客户端收到 16 个生成 token 即关闭，随后采集 60 秒两端指标和独立恢复请求的回包。[取消、队列与请求日志](../results/reports/pd-active-cancel.md)

在同一套 Mooncake 2P2D 部署中，又对比了 Prefill 的 H256 滑窗内核。沿单条 8K 请求核对 TP2 的实际分块、两 rank 交接、首 token 等待和逐 token 输出。[滑窗 Prefill 实测与复现](../results/reports/pd-window-stage1.md)

沿用这份候选再同步提交四条 8K 请求，三波的最慢首 token 中位延迟从 87.973 降至 71.293 秒。后置观测显示 Prefill 仍为单序列分块，报告按四次生产端交接和四条响应结束逐项列出时刻。[四并发复测](../results/reports/pd-window-stage1-c4.md)

## NIXL 2P2D 的两次部署

同一份 31B IT BF16 权重，Prefill 用 GPU 0、1，Decode 用 GPU 2、3，均为 TP2 + eager。验证程序先让 Decode 独立回答算术题，得到 42，再将同一提示交给 Prefill 生成 KV。每次握手使用新的 cache salt。客户端把生产者返回的远端块号、引擎和请求标识交给 Decode。随后核对回答、外部 token、本地计算量、连接器成功字节和失败事件。[验证程序](../distributed/pd/verify_nixl.py)

| 缓冲位置 | 本轮结果 | Decode 侧观测 |
| --- | --- | --- |
| GPU 直接注册，默认 KV 预算 | 失败；返回内容与独立计算的 42 不符 | 外部 token 计数增加 601，但成功传输 0 字节，两次传输失败；Prefill 两个 worker 均报告在 UCX 传输时收到 SIGSEGV。[回包与计数](../results/raw/pd/31b-nixl-device/requests/round-1.json) · [两条 UCX 错误](../results/raw/pd/31b-nixl-device/prefill/ucx-failure.txt) |
| 主机缓冲，KV 池上限每 rank 2.5 GiB | 三轮均回答 42，与独立计算相同 | 每轮外部 601、本地重算 0、成功传输 2 次、失败 0 次，传输计数每轮新增 3,287,285,760 字节。[逐轮请求及收发指标](../results/raw/pd/31b-nixl-host/requests/) |

三轮的 rank 传输事件时长之和分别为 3.062、4.732、4.463 秒，六个事件合计的连接器字节数除以时长之和为 **0.749 GiB/s**。这些字节取自 `vllm:nixl_bytes_transferred_sum`，其中包含该连接器的传输布局。客户端还分别计时两次完整 HTTP 调用，包含模型计算、握手和返回。两次部署同时调整了缓冲位置与池上限，数据支持主机缓冲配置可运行；GPU 直传失败的驱动级根因仍待确认。[成功运行的生产者参数](../results/raw/pd/31b-nixl-host/prefill/command.sh) · [原始数据](../results/raw/pd/31b-nixl-host/requests/round-1.json)

最后提交一次仅生成交接信息的 Prefill 请求，随后跳过 Decode。约 31 秒后，生产者端过期计数增加 2（TP2 侧的计数增量）。这次覆盖了未消费交接的过期路径。实验结束后已回收两侧服务。[租约记录](../results/raw/pd/31b-nixl-host/requests/lease.json) · [运行退出状态](../results/raw/pd/31b-nixl-host/task.status)

在与清单匹配的四卡 Linux 环境及仓库根目录可复现主机缓冲配置。

后续只读审计将两个 Prefill worker 的故障定位到 UCX/TCP 响应远端 GET 的 CPU 复制路径。镜像可加载 MACA IPC 和复制组件，当前容器的 verbs 枚举为 0 HCA。另以已安装源码的 CPU 对照核实了 Hybrid KV 分支跳过无效块 ID 上报的行为。该报告保留现场事实、源码条件和仍需运行时验证的关联。[NIXL 传输故障与回收覆盖](../results/reports/nixl-transport-audit.md)

```bash
python -P scripts/c500_triton_attention/prepare.py
run=$(mktemp -d)
INFERLAB_NIXL_BUFFER=cpu bash distributed/pd/run_nixl.sh "$run"
```
