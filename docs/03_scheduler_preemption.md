# 一条已经生成 16 个 token 的请求，为什么要重新计算 143 个位置？

在两张 C500 上运行 Gemma 4 26B-A4B-it 时，把 BF16 KV 池从每卡 256 MiB 缩到 64 MiB，四条并发请求仍能开始生成。随着输出增长，调度器三轮共抢占 6 条请求，重新执行 1,002 个序列位置；足额池中同样的请求全程没有抢占。[压力组逐请求调度记录](../results/raw/scheduler-preemption/pressure/scheduler.jsonl) · [足额池逐请求调度记录](../results/raw/scheduler-preemption/control/scheduler.jsonl)

## 跟踪第一轮被中断的乘法题

“7 乘以 8”输入恰好 128 个 token。模型读完这些输入即可给出第一个输出 token。到第 16 个输出刚生成时，缓存中已有 128 个输入位置和 15 个已经作为后续输入使用的输出位置，合计 143。此时 `Scheduler._preempt_request` 释放它的 KV 块，重置已计算位置，把请求送回等待队列。恢复后调度器实际再次下发位置区间 `[0,143)`。最终它输出了 96 个 token，首个数值 56 正确。它一共调度 366 个位置，其中 223 个位置各算一次，另有 143 个位置算了第二次。[流式输出和响应 ID](../results/raw/scheduler-preemption/pressure/round-1.json) · [按同一 ID 对齐的抢占和恢复](../results/raw/scheduler-preemption/pressure/scheduler.jsonl)

同一轮的“8 乘以 9”在第 64 个输出时被抢占，恢复后重排 `[0,191)`。四条请求合计有 `4 × (128 + 96 − 1) = 892` 个唯一位置，实际调度了 `892 + 143 + 191 = 1,226` 个。**重复工作占实际调度工作的 27.24%**；若以无重算所需的 892 个位置为分母，则额外工作量为 37.44%。三轮的数量相同，被抢占的具体问题可以不同。[三轮核对结果](../results/raw/scheduler-preemption/summary.json)

![两种 BF16 缓存预算下首轮四条请求的输出 token 到达曲线](../results/figures/scheduler-preemption.png)

横轴从客户端发送各自请求开始。曲线的水平段表示在这段时间里客户端暂未收到新 token。抢占次数、被选中的请求与重新调度的位置来自引擎记录，单独一段水平线无法判断等待原因。[制图脚本](../tools/report_generator/preemption_timeline.py)

## 负载和计数口径

用 GPU 2、3 做 attention TP2，模型权重为 BF16。每组单独启动引擎，在一次单请求预热后发三轮相同的四请求并发突发。四道乘法题使用已保存的 128 个输入 ID，`temperature=0`、`ignore_eos=true`、`max_tokens=96`。首个整数评分检查 42、56、72、45；到固定长度的后续文本全部保存。三轮和各组都重用相同输入 ID，每次服务最多接受 4 条并发、256 个上下文位置和每步 512 个 token。使用 eager 和 Triton Attention，关闭异步调度和前缀缓存，不使用推测解码。其他 GPU 同期运行了独立的 KV 精度实验，CPU、存储与宿主机资源共享。先前权重哈希任务于 UTC 03:30:28 完成，第一组于 03:30:59 启动。[原始输入](../results/raw/scheduler-preemption/pressure/prompts.json) · [配置、时间和源码指纹](../results/raw/scheduler-preemption/pressure/environment.json) · [启动命令](../benchmarks/kv_cache/preemption/run.sh)

观察类沿用镜像 Scheduler 的选择、分配和释放实现。在 `_preempt_request` 记录被释放请求的前沿；在 `_update_after_schedule` 读取该步最终确定下发的起点和数量，累计每个请求与此前调度过的位置区间重合的部分；在完成时写出一次逐请求记录。验收逐条检查 `scheduled = unique + repeated`、释放前沿之和与实际重排位置数相同，再与每轮 `vllm:num_preemptions_total` 增量独立核对。当前版本调度器只在首次 prefill 记录请求的 prompt 来源统计，因此单看 API 输入 token 数无法恢复这 1,002 个重复位置。[观察类](../benchmarks/kv_cache/preemption/observed_scheduler.py) · [逐轮核对脚本](../benchmarks/kv_cache/preemption/summarize.py)

## 容量、质量与客户端耗时

BF16 的两组共 24 条请求，首个整数全部正确。按相同题目和轮次比较，每条完整 96-token 序列有 9/12 对逐位一致，另外 3 对的前四个 token ID 一致，随后分歧。强制生成 96 个 token 会继续产生答题以外的内容。将两组的语义正确、完整序列一致性和重算分别记录，可以独立核对三者。[足额池三个请求批次](../results/raw/scheduler-preemption/control) · [压力池三个请求批次](../results/raw/scheduler-preemption/pressure)

各轮请求延迟先对四条请求取中位数，再对三轮取中位数。突发完成时间是从发起四条请求到最后一个响应结束。KV 池峰值来自约 100 ms 轮询的引擎指标；板卡显存取每轮请求前后的 `mx-smi --show-memory`，含权重、KV 池和运行时常驻分配。两个 BF16 服务的 rank 0 均报告模型加载占用 23.91 GiB。[压力组启动记录](../results/raw/scheduler-preemption/pressure/environment.json) · [对照组启动记录](../results/raw/scheduler-preemption/control/environment.json)

| 观测量 | 64 MiB BF16 | 256 MiB BF16 | 64 MiB FP8 E4M3 |
| --- | ---: | ---: | ---: |
| GPU 池块数 / 引擎容量（token） | 204 / 561 | 819 / 2,254 | 409 / 1,125 |
| 256-token 满长请求的估计并发 | 2.19 | 8.81 | 4.40 |
| KV 池采样峰值 | 98.52% | 37.65% | 75.49% |
| 两卡各自板卡常驻显存，约 GiB | 27.61 | 27.79 | 27.61 |
| 12 条请求的抢占次数 / 重算位置数 | 6 / 1,002 | 0 / 0 | 0 / 0 |
| 首个整数答对 / 完整 96 token 与足额 BF16 相同 | 12 / 9 | 12 / 12 | 12 / 7 |
| TTFT / TPOT（ms） | 156.9 / 75.5 | 233.8 / 69.2 | 164.9 / 63.5 |
| 单请求端到端中位数（s） | 7.331 | 6.807 | 6.198 |
| 四条全部完成（s） | 11.331 | 6.810 | 6.202 |

第三组保留原有 BF16 权重、调度器、worker 和 64 MiB/rank 预算，只增加 `--kv-cache-dtype fp8_e4m3`，使用镜像默认缩放策略。同一预算里可供分配的块从 204 增至 409。FP8 三轮中均观测到 4 条请求同时运行，调度器与 Prometheus 逐轮都记录零抢占，全部唯一位置仅执行一次。64 MiB 两组直接对比，8/12 对完整输出 token ID 一致，四道题三轮的首个整数均一致。该工作量可由 64 MiB FP8 完成而无需重算。[FP8 设备配置及引擎日志](../results/raw/scheduler-preemption/pressure-fp8/environment.json) · [FP8 请求和逐位置记录](../results/raw/scheduler-preemption/pressure-fp8)

每组只做了一次单请求预热。64 MiB 的两个组首轮四请求都明显慢于随后两轮，表中列的是三轮中位数；三组也未随机交错启动。实际释放块、重排区间和请求数可以逐轮复核。客户端时长同时包括排队、调度、模型执行与流式发送，不能把这部分差值全部归因于重新执行 1,002 个位置。[各轮独立计数、耗时与输出哈希](../results/raw/scheduler-preemption/summary.json)

## 复现

在两张空闲 C500 上运行以下命令，服务只监听本机端口。每组原始目录均须是新目录；已有组可以直接复核。脚本输出逐请求 token ID、到达时间、抢占前沿、实际重排区间和原始 Prometheus 行。

```bash
run=$(mktemp -d)
bash benchmarks/kv_cache/preemption/run.sh "$run" pressure
bash benchmarks/kv_cache/preemption/run.sh "$run" control
bash benchmarks/kv_cache/preemption/run.sh "$run" pressure-fp8
python benchmarks/kv_cache/preemption/summarize.py "$run" > "$run/summary.json"
```
