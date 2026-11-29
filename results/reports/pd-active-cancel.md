# 经 Mooncake 代理断开生成流后，Decode 做了什么

三次独立观察都在收到 16 个生成 token 后关闭连接，之后的 60 秒窗口内，Decode 生成计数均停在 16，独立恢复题均回答 42。单独启用官方请求日志的一次，在 Decode 的 `AsyncLLM.abort` 中查到了相同请求 ID。该日志证明 API 已向 EngineCore 提交取消，当前记录没有 EngineCore 的逐请求执行回执或物理页释放回执。[带 ID 的观测](../raw/pd-long-context/cancel-diagnostic/pd/cancel/status.json)

探针经原版代理发送恰好 2,048 个输入 token，要求最多生成 4,096 个 token，关闭 EOS 提前终止。代理的 Prefill 侧单独生成 1 个交接 token，Decode 收到的请求保留 4,096 上限。客户端取得至少 16 个生成 token 后退出 HTTP 响应上下文，记录每个已接收 SSE 数据块的到达时间和 token 数。通过唯一 SSE ID 派生该请求的 transfer ID 哈希，与两个 Prefill rank 的成功发送事件逐一匹配。[客户端与分类条件](../../distributed/pd/cancel_probe.py) · [原版代理版本](../raw/pd-long-context/launch-contract.json)

断流前先读取两端的 running、waiting、缓存使用率、抢占、各类 prompt 来源、生成 token 和各 finish reason。关闭后最多观察 60 秒，每秒尝试抓取两端快照，用单调时钟和剩余时长约束采样。随后另发一道 `6 × 7`，只将它用于验收服务恢复。要将停止原因归给这一条请求，探针还要求 Decode 完成原因合计恰好增加 1，并与生成量及长度上限相符。只有实际生成数等于 4,096 且唯一完成原因为 length，才计作跑满长度。

## 原始故障后的一次观察

首次在 32K 四并发出现连接器等待故障后执行。客户端第 16 个 token 抵达约 4.305 秒时断开。最后有效双端快照位于断流后 59.051 秒，Decode 新增 2,048 个外部 prompt token、本地新算 0、生成 16 个 token。第一次断流后快照至最后一次快照之间，生成量增量为 0。两个生产 rank 的事件都与该 SSE ID 匹配。两边队列回到探针建立的基线，独立请求回答 42，Decode 的 stop、length、abort、error、repetition 计数却都增加 0。先前长提示故障和其手动收敛有独立记录，因此这一次作为故障后的观察保留。[部分流及判定](../raw/pd-long-context/pd/cancel/status.json) · [全部时间点](../raw/pd-long-context/pd/cancel/polls.jsonl) · [恢复回包](../raw/pd-long-context/pd/cancel/recovery.json)

## 长负载成功后的独立观察

最后一格预热和三个正式波次均通过后，客户端于 4.228 秒收到第 16 个生成 token，随即断开。Prefill 两个 rank 的发送 ID 均与这条 SSE 对应，Decode 新增 2,048 个外部输入、0 个本地输入和 16 个输出。断流后的第一对快照至最后一对快照间，后续生成量增加 0，Decode 的 running 减少 1，KV 使用率减少约 2.04 个百分点。断流后 59.044 秒的有效双端快照中，running、waiting 和总 KV 使用率均已回到请求前基线，恢复题回答 42。五种完成原因计数增量仍皆为零，因此这次默认指标的原因分类未通过，矩阵状态为 0，取消分类状态为 1。[完整回执和部分流](../raw/pd-long-context/retry/pd/cancel/status.json) · [60 秒双端快照](../raw/pd-long-context/retry/pd/cancel/polls.jsonl) · [恢复题](../raw/pd-long-context/retry/pd/cancel/recovery.json)

## 带官方请求日志的干净服务

矩阵结束后用新服务仅启用官方 `--enable-log-requests --max-log-len 1`，重新做一次断流诊断。5.147 秒收到第 16 个 token 时关闭。Decode 的 `async_llm.py:761` 打印了相同 SSE ID 加内部样本后缀的 `Aborted request(s)`。在 59.043 秒的最后有效快照，Decode 外部输入增加 2,048、生成增加 16、本地重算和所有完成原因均增加 0，队列和 KV 使用率均回到基线，恢复题回答 42。探针的 `attribution_conclusive=false` 对应仅凭完成原因计数的分类，独立的 `decode_abort_dispatch.confirmed_with_observation=true` 记录了带 ID 的取消提交，诊断退出 0。[精确日志行、部分流及配对](../raw/pd-long-context/cancel-diagnostic/pd/cancel/status.json) · [双端逐秒采样](../raw/pd-long-context/cancel-diagnostic/pd/cancel/polls.jsonl) · [实际命令](../raw/pd-long-context/cancel-diagnostic/pd/decode/command.sh)

随后经同一代理同时提交四条不同算式。四条请求实际并发，整波 6.125 秒，四个返回 ID 各不相同。13 × 7、12 × 6、11 × 11、12 × 12 的回包分别为 91、72、121、144，与各自输入和答案一一对应。这一小波检查了相异输入经代理交接后是否返回正确结果。长负载矩阵另按输入哈希、实际 token 数、来源与传输集合验收。四项均完成后，07:28 UTC 确认四张卡无进程，四个服务端口无监听。[四条请求、答案及 ID](../raw/pd-long-context/cancel-diagnostic/pd/cancel/semantic-wave.json) · [补充实测命令](../raw/pd-long-context/cancel-diagnostic/arm-source/pd/supplemental-command.json) · [端口释放](../raw/pd-long-context/cancel-diagnostic/pd/port-release.json) · [四卡释放](../raw/pd-long-context/cancel-diagnostic/arm-source/pd/released-mx-smi.txt)

## 请求取消与完成计数走两条路径

镜像内的代理使用 HTTPX 异步上下文读取 Decode SSE。当前 ASGI 2.3 路径下，Starlette 收到客户端断开后取消转发任务，HTTPX 在退出流上下文时关闭下游响应。vLLM 的取消分支可以先从本地输出处理表移除请求，再向 EngineCore 提交 abort；以后送到的同 ID EngineCore 输出会被跳过。每步生成 token 计数和按完成原因计数分别来自迭代统计与已完成请求列表。这个执行路径能解释“生成 16、没有新增完成原因”同时出现。当前运行的默认配置关闭逐请求记录，源码路径不能代替本次请求的 EngineCore abort 回执。[本镜像源码路径、行号与 SHA-256](../raw/pd-long-context/cancel-lifecycle-source.json)

队列恢复、生成计数停止增长、外部 KV 全命中和算术恢复各有独立证据。缓存使用率为引擎聚合采样，不能跟踪这条请求占用的每个物理 KV 页。此前 NIXL 中未被 Decode 领取的交接过期属于另一种连接器与生命周期。[NIXL 租约观测](../../docs/08_pd_disaggregation.md)

可在四卡同版镜像上单独复现带日志的诊断，无需重跑性能矩阵。入口在断流观察、独立恢复完成后，追加相同的四并发语义请求。历史现场四并发检查使用同一个 Python 入口追加执行，具体调用保存在原件中。

```bash
cd /data/MetaX-InferLab/repo
run=$(mktemp -d /data/MetaX-InferLab/runs/31b-pd-cancel-repro-XXXXXX)
VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=1800 bash distributed/pd/run_sweep.sh "$run" cancel-only
```
