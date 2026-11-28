# 26B-A4B 模型内的专家路由与通信

一次专家层计算经过三次交接。Router 先把每个 token 的分数变成专家编号和权重；DeepEP 把激活送到对应的 rank；专家完成矩阵乘以后，结果再由 DeepEP 送回。模型级 trace 能把等待对端的通知 kernel、搬运本身和实际的专家矩阵乘分别找出来。

## 两张卡的 EP2 设备记录

运行配置为 DP2、Attention TP1、EP2，BF16 eager，DeepEP high-throughput。开启 profiler 后顺序发送两条 15-token 的请求，每条生成 2 token，再停止 profiler。取两份 worker 的 Kineto 原始记录，按文件名中的 DP/TP/EP 标记区分 rank。两条文本都因到达长度上限结束。下面的用时是 profiler 打开期间该设备内同一类 kernel 的区间并集。采集过程还覆盖了没有本地用户 token 的协同步骤。[两卡逐符号与逐阶段统计](../results/raw/moe-profile/ep2/summary.json) · [EP0 事件](../results/raw/moe-profile/ep2/dp0_pp0_tp0_dcp0_ep0.json.gz) · [EP1 事件](../results/raw/moe-profile/ep2/dp1_pp0_tp0_dcp0_ep1.json.gz)

| 设备内区间并集（ms） | EP0 | EP1 |
| --- | ---: | ---: |
| Router 选择与权重 | 1.43 | 1.42 |
| 生成派发布局 | 2.30 | 2.30 |
| 派发通知 | 19.43 | 82.94 |
| 派发激活 | 4.49 | 8.98 |
| 专家 GEMM | 20.43 | 19.77 |
| 回收通知 | 1.93 | 26.26 |
| 回收结果 | 5.60 | 6.07 |
| 专家 token 排列 / 本地加权求和 | 1.76 / 1.32 | 1.73 / 1.17 |
| 其余 kernel | 70.11 | 68.81 |

两侧各看到 210 个 `_gemma4_routing_kernel`，以及各 210 个布局、派发和回收 kernel。EP0、EP1 的专家矩阵乘分别出现 420、418 次，符号均含 `mctlass::gemm::kernel::MacaGemmMoe`。通用 BLAS 矩阵乘、激活函数、Attention 等归在“其余”。此次 trace 未给共享专家提供独立且可关联的范围，故共享专家的单独耗时仍待测。GPU 使用了 DeepEP 的 `intranode::dispatch` 和 `intranode::combine`；准备布局的函数名虽然含 `internode`，其作用由 `get_dispatch_layout` 确定。[符号级记录](../results/raw/moe-profile/ep2/summary.json)

把范围缩到 EP0 的一条实际前向，可看到 15-token prefill 的 30 层共调用 60 个专家 GEMM，设备工作量合计 4.97 ms；同一 rank 一步单 token decode 中有 60 个，合计 2.30 ms。EP1 对应为 4.99 和 2.27 ms。只统计被同一设备、同一 stream 的 `execute_context_…_generation_…` 范围完整包含的 kernel。EP1 的 82.94 ms 派发通知中有 77.81 ms 落在这些明确步骤之外，因此不能把整段通知时间分摊为每个真实 token 的网络延迟。[按 GPU 执行范围的分类](../results/raw/moe-profile/ep2/summary.json)

实机实现中，所有 token 都经过第 716 行的 `self.mlp`。启用 MoE 的层另在第 723 行调用 `self.moe`，随后把两条分支相加。第 1580 行的 `num_shared_experts = 0` 对应 FusedMoE 侧的元数据。通用 GEMM 也可能服务于 Attention 投影等模块，此次 trace 缺少常开 MLP 到设备事件的唯一关联，无法从通用矩阵乘中分离其耗时。[镜像源码位置与校验值](../results/raw/moe-profile/gemma4-source.json)

两卡中，dispatch 和 combine 数据搬运的并集分别是 10.09、15.05 ms，与各自已识别的专家 GEMM 时间区间交集均为 0 µs。将通知 kernel 一并计入，交集仍为 0 µs。这一观察限于当前 eager 运行、两条短请求和可以定位的 kernel。全局调度重叠还涉及其他请求以及其他 rank，不能跨卡直接相加。[通信与专家矩阵乘的区间交集](../results/raw/moe-profile/ep2/summary.json)

## 四张卡的 TP2 × DP2 × EP4

两组 attention TP2 对应 DP0 和 DP1，四个 rank 共同组成 EP4 专家组。和 EP2 一样，端到端压测另行完成。独立 profiler 窗口里顺序发送两条 15-token 提问，各返回 2 token 并达到长度上限。四份 worker 记录捕获了 8,949–8,958 条设备 kernel，每张卡均有 180 个有符号的 router、dispatch、combine。各阶段在同一卡上的区间并集如下。[四个 worker 的可重放记录](../results/raw/moe-profile/ep4) · [分 rank 统计和符号](../results/raw/moe-profile/ep4/summary.json)

| 设备工作区间并集，ms | DP0·TP0·EP0 | DP0·TP1·EP1 | DP1·TP0·EP2 | DP1·TP1·EP3 |
| --- | ---: | ---: | ---: | ---: |
| Router 选择与权重 | 1.23 | 1.21 | 1.20 | 1.22 |
| 计算派发布局 | 2.11 | 2.10 | 2.09 | 2.11 |
| 派发通知 | 99.26 | 118.64 | 108.67 | 73.28 |
| 派发数据 | 26.70 | 25.33 | 29.50 | 27.22 |
| 专家 GEMM | 12.90 | 12.88 | 12.68 | 12.32 |
| 回收通知 | 26.08 | 29.26 | 34.77 | 13.43 |
| 回收结果 | 17.86 | 17.47 | 17.90 | 17.37 |
| 专家 token 排序 / 结果加权求和 | 1.43 / 1.09 | 1.44 / 1.30 | 1.42 / 1.08 | 1.43 / 1.09 |
| 其余 kernel | 66.53 | 103.19 | 128.57 | 76.23 |

在设备标出的 15-token prefill 内，每个 rank 出现 60 个专家 GEMM，各自合计 2.85–3.06 ms。单 token decode 中各有 58–60 个，合计 1.69–1.73 ms。整段 profiler 窗口里的 DeepEP 搬运与专家 GEMM 在四张本地设备上均没有可见时间交集。派发通知的等待散布在不同执行步骤，比如 EP0 有 62.80 ms 落在标记的 decode 内，而 EP2 有 103.51 ms 落在可唯一对齐的执行区间以外。两组独立采集的协同前向数不同，整窗时长不能直接用作 EP4 对 EP2 的单请求加速比。[逐执行范围和交集](../results/raw/moe-profile/ep4/summary.json)

四个 worker 各有 366 个 BF16 和 6 个 INT32 的显式 MCCL AllReduce，已保留在“其余 kernel”的符号细项中。仅凭内核名无法确定每次 AllReduce 属于哪个进程组。共享 FFN 与通用 BLAS 的归因限制也同样适用于这里。[原始符号与分类依据](../results/raw/moe-profile/ep4/summary.json)

## 如何复算

`tools/trace_analyzer/moe.py` 流式读取原始或紧凑版 Chrome trace。设备 kernel 优先按真实符号分类，只有能通过同一 external ID 唯一关联到已识别 host op 的事件才从 host 继承类别。CPU 事件独立汇总，GPU 拷贝和 memset 单独计数。同一张卡跨 stream 的区间并集反映被 kernel 占用的时间；各阶段可能重叠，不宜把并集跨 rank 相加作为请求时长。[归类器与规则](../tools/trace_analyzer/moe.py)

```bash
python tools/trace_analyzer/moe.py \
  ep0=results/raw/moe-profile/ep2/dp0_pp0_tp0_dcp0_ep0.json.gz \
  ep1=results/raw/moe-profile/ep2/dp1_pp0_tp0_dcp0_ep1.json.gz \
  -o /tmp/inferlab-ep2-summary.json
```

仓库内紧凑 trace 保留每个完整事件的名称、类别、起止所需时间、external ID、GPU stream、形状与启动资源。汇总文件记录采集时完整 gzip 文件的 SHA-256，可回到服务器原件复核。派发和回收覆盖通知、同步和实际搬运，这两次短请求的 trace 缺少逐笔字节计数，因此无法据此求有效链路带宽。[两卡可重放事件](../results/raw/moe-profile/ep2)
