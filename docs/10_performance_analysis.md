# 怎么读这些性能数字

一条请求先等待首 token，然后按解码节奏陆续收到后续 token。并发增加时，服务还要决定谁先进入这一步。四卡带来的变化可以落在其中一个环节，也可以增加通信等待。此处把同一工作负载下的端到端测量放在一起。

## 张量并行为什么要固定输入长度和并发

31B，BF16，512 输入 / 128 输出，并发 4 的三轮测试中，TP2、TP4 的聚合输出吞吐分别为 **65.14、102.75 token/s**。两组在同一并发下的前缀命中率一致；并发 1 和并发 4 两个负载之间的命中率不同。图中的每个点是三轮指标的中位数，点旁的小样本为各轮观测。[原始三轮与全部负载](../results/processed/serving.csv)

![四卡与两卡的输出速度和首 token 等待](../results/figures/31b-tp-scaling.png)

## 哪种变化能传到用户请求

| 改变 | 可比较的工作负载 | 实际观察 |
| --- | --- | --- |
| 固定每卡 64 MiB KV，改变存储精度 | 26B TP2，同一批四并发请求，128 输入、96 输出，三轮 | BF16 / FP8 的可用块数为 204 / 409。抢占由 6 次降至 0，重算位置由 1,002 降至 0。每批四条请求完成时间中位数为 11.331 / 6.202 秒。将 BF16 预算加至 256 MiB 也消除了抢占。在这一组数据里，时间差还包含执行路径和各轮启动后的波动。[调度记录与流式返回](03_scheduler_preemption.md) |
| 增加完整 Dense 副本 | 31B BF16，TP1、eager、显存预算 0.97，总并发 4，512 输入、128 输出 | 1、2、4 个副本合计分别为 **30.69、41.21、45.95 输出 token/s**。四副本使用 uni 执行器并依次读取权重，服务就绪后由 vLLM 分配请求。[副本负载、启动差异与原始记录](06_parallelism.md) |
| 复用同一前缀 | 26B TP2，重复 1536-token 提示，三次正式流式请求 | 缓存关闭 / 开启的 TTFT 中位数为 520.25 / 88.46 ms。换用新提示时为 523.72 / 523.19 ms。[服务与命中计数](../results/reports/kv-serving.md) |
| 替换 RMSNorm | 26B 形状，8192 × 2816 BF16；另测 512 输入、8 输出的实际请求 | 官方 / TileLang 的算子延迟为 167.44 / 92.92 μs。模型内两种路径生成的 token ID 相同，端到端中位数为 540.64 / 542.66 ms。[算子与请求对照](05_kernel_optimization.md) |
| 按专家拆分 | 26B TP4，并发 4、512 输入、128 输出 | 原 TP4 / 同四卡开启 EP4 的输出吞吐为 215.16 / 210.11 token/s。这一对服务均为 DP1。[专家层的执行与路由](07_moe.md) |
| 预填充和解码分成两个实例 | 31B 的 TP4 与两侧各 TP2，512 输入、128 输出、并发 1 | Mooncake 真正搬运 KV。分离后的 TTFT P50 从 251 增至 461 ms，吞吐从 34.78 降至 24.87 token/s。[服务侧外部 token 与传输事件](08_pd_disaggregation.md) |
| Attention 与 FFN 分到两组卡 | 两条各 128-token 序列，hidden 512，合成单层、两专家 | 同卡参考 / 跨组运行的中位数为 1.322 / 1.864 ms。双向各搬运 256 KiB 激活，两组不同拓扑的输出均通过数值校验。[A/F 数据流和逐段耗时](09_af_disaggregation.md) |

## 比较的边界

- 服务主表按每轮 12 个正式请求计数，2 个预热请求另记。吞吐是总输出 token 除以这一轮的客户端耗时；延迟列是三轮分位数的中位数。PP 探针、缓存对照、离线 kernel A/B 使用了不同长度与样本数，在各自报告中对照。
- 31B DP1/DP2/DP4 的 0.97 + eager 试验与 0.85 的 TP 图模式分开呈现。DP2 测试期间，其他卡上有独立实验。该运行完成首组三轮后，启动脚本更新触发了重复压测并覆盖第一轮的服务端起始快照。保留首组三份有时间戳的客户端结果；仅第 2、3 轮可对账两个副本的工作量。[客户端指标](../results/raw/parallel/31b-dp2/metrics.json) · [副本计数](../results/raw/parallel/31b-dp2/replica-counters.json)
- 推理服务的正确答案、token 数和 kernel 数值误差分别检验不同层次。低精度 KV 有算子层数值证据；模型质量和在线业务分布需要另设评价集。独立 kernel 延迟、通信事件之和和请求端到端时间也有各自的计时边界。

## 从原始数据重建结果

```bash
python tools/report_generator/serving.py
python tools/report_generator/configurations.py
python tools/report_generator/tp_scaling.py
```

第一个命令逐轮检查请求成功数、实际输入和输出 token 数、并发以及三个重复轮次，再重建 CSV。第二个命令从实际启动命令导出显式参数，索引中包括曾启动失败或语义验收失败的配置。第三个命令使用 Matplotlib 重建上图。[服务结果 CSV](../results/processed/serving.csv) · [并行配置](../configs/parallel/observed.json) · [PD 配置](../configs/pd/observed.json) · [官方基线清单](../results/reports/baseline-inventory.md)

## 可用于项目经历的实测表述

在单机 4 张沐曦 C500 上复现 Gemma 4 31B 与 26B-A4B 推理，建立包含语义验收、固定 token 请求、设备 trace 和通信计数的基线。31B 在 512 输入、128 输出、并发 4 的固定负载下，从两卡 TP 扩到四卡，聚合输出吞吐从 65.14 提升到 102.75 token/s。针对 512 维注意力头，验证更小的 Triton tile 可满足共享内存上限；对 RMSNorm 的算子提速进一步做模型内 A/B，记录了相同输出及未见端到端提速的结果。[Attention 验证](04_attention.md) · [算子与模型内 A/B](05_kernel_optimization.md)
