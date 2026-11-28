# 跟一条聊天请求走过四张 C500

在 26B-A4B 的 TP4 验收中，客户端向 `/v1/chat/completions` 提交 “What is 6 times 7? Answer in one short sentence.”。响应正文为 “6 times 7 is 42.”，模型计费口径记录了 27 个输入 token 和 10 个输出 token。这条请求适合用来分清三个问题：谁决定这一步算哪些 token，谁为它们保留位置，谁实际读写 GPU 上的 KV。[原始响应](../results/raw/kv-cache/smoke.json) · [同次启动日志](../results/raw/kv-cache/tp4-26b-startup.log)

```mermaid
flowchart TD
    A["客户端"] -->|"聊天请求"| B["API Server<br/>应用模板并提交请求"]
    B -->|"生成结果"| A
    B --> C["EngineCore<br/>将请求送入调度器"]
    C --> D["Scheduler<br/>选出本步要算的 token"]
    D <--> K["KVCacheManager<br/>查找、分配与回收块"]
    D --> E["Executor<br/>交给四个 TP Worker"]
    E --> F["GPUModelRunner<br/>组装位置、块表和批次"]
    F --> G["Gemma 层<br/>QKV、Attention、专家计算"]
    G --> H["采样 token<br/>调度器更新请求状态"]
    H -->|"继续生成"| D
    H -->|"输出"| B
```

**先看 27 个输入 token。** API 端的 `create_chat_completion` 渲染消息，并通过 `engine_client.generate` 把请求交给引擎。引擎在 `AsyncLLM.add_request` 处理请求，再将其交给 EngineCore。客户端看到的首 token 等待时间包含这些前端工作、排队、GPU 计算和回传。[聊天入口](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/entrypoints/openai/chat_completion/serving.py#L225) · [异步引擎接收请求](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/v1/engine/async_llm.py#L283)

**跟进调度器。** 每个调度步，EngineCore 调用 `Scheduler.schedule`。首次调度等待队列中的请求时，调度器查询可复用的前缀块，并为新计算的部分申请槽位。调度结果带着本步的 token 数与分组块信息送到执行器。预算吃紧时，分配可能失败，调度器要等待资源或抢占请求。该实例允许最多 4 条并发序列，混合缓存按不同层组管理。[EngineCore 的执行步](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/v1/engine/core.py#L583) · [等待队列查找前缀块](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/v1/core/sched/scheduler.py#L873) · [分配槽位](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/v1/core/kv_cache_manager.py#L347)

**来到其中一张卡。** TP rank 上的 Worker 把调度结果交给 GPUModelRunner。Runner 准备输入位置与 Attention 元数据，调用模型前向。一个 Gemma Attention 层先投影出本 rank 的 Q、K、V，对 Q、K 应用相应的位置编码，随后调用 `self.attn(q,k,v)`。Block table 把序列的逻辑页映射到本 rank 缓存池的物理页。启动日志显示，四个 rank 选中了 `TRITON_ATTN`，专家计算选中了 `TritonExperts`。这次可运行的服务沿用了基线工程中 512 维 Attention 的 tile 调整。[Worker 调用 Runner](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/v1/worker/gpu_worker.py#L1113) · [模型前向](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/v1/worker/gpu_model_runner.py#L3957) · [Gemma QKV 到 Attention](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/model_executor/models/gemma4.py#L517) · [运行时后端证据](../results/raw/kv-cache/tp4-26b-startup.log)

**跟着第一个输出 token 回去。** 采样结果交给 `Scheduler.update_from_output` 更新序列。若继续生成，下一步携带新增 token 的位置和原请求的块表；滑窗层可以逐步释放旧窗口，完整 Attention 层继续保留更早的 KV。终止后释放请求持有的块引用，其他请求正在引用的块继续存活，可缓存的完整块也可能在被驱逐前再次命中。[调度结果回写](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/v1/core/sched/scheduler.py#L1733) · [释放请求持有的引用](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/v1/core/kv_cache_manager.py#L570) · [混合缓存的实测容量](03_kv_cache.md)

26B 的请求与响应、后端选择可从这次实测记录核查。图中引擎内部的函数顺序来自代码阅读。用于解释调度、缓存、Runner 和 Gemma 层的 10 个安装文件已逐字节核对 vLLM v0.28.0，MetaX 插件与实验 Attention 调整另计。[安装文件 SHA-256 对照](../results/raw/kv-cache/source-manifest.json)

## 沿一条已采样请求核对设备侧

换到 **31B Dense、TP1、PP4、BF16、eager**。这里有一个独立的 profiler 窗口：完成常规测速后，脚本开启采样，仅向 `/v1/completions` 发送 token ID 17 到 24，取回响应后立即结束采样。响应 `cmpl-ae97311e66a0fa25` 的 usage 记录了 8 个输入、3 个输出 token，结束原因为 `length`。返回的文本为空；这条合成请求用于核查执行。模型语义由采样外的算术回答另行验证。[实测启动参数](../results/raw/parallel/31b-pp4/command.sh) · [请求与采样顺序](../benchmarks/serving/run_pp_case.sh) · [原始响应](../results/raw/parallel/31b-pp4/profile-request.json) · [同服务的语义回复](../results/raw/parallel/31b-pp4/semantic.json)

先看 rank 0 的设备事件。它出现了 45 次 `kernel_unified_attention`。该 stage 承担 15 层，与一次 Prefill 产生首 token、再做两步 Decode 的 3 次前向相符。沿 `nccl:send 0->1` 找到下一段，rank 1 有对应的接收标记，随后向 rank 2 发送；rank 2 再向 rank 3 发送。三个相邻 stage 的交接都出现了 3 次。平台实际执行的通信 kernel 名称包含 `mcclKernel_SendRecv`。[四个 worker 的事件摘要](../results/raw/parallel/31b-pp4/trace-summary.json)

| PP stage | 设备 kernel 事件数 | 其中统一 Attention 次数 | 设备侧 P2P 标记 |
| --- | ---: | ---: | --- |
| 0 | 1036 | 45 | 发往 1 × 3 |
| 1 | 1077 | 45 | 从 0 接收 × 3，发往 2 × 3 |
| 2 | 1030 | 45 | 从 1 接收 × 3，发往 3 × 3 |
| 3 | 1110 | 45 | 从 2 接收 × 3 |

在 Perfetto 中打开压缩的 Chrome trace，可按 stage 和 stream 查看每个 kernel 的起止位置。采样配置关闭了前端追踪；设备事件通过独占请求窗口与 HTTP 响应关联，每条事件本身没有 HTTP 请求 ID。这里能直接核查四个 stage 的 Attention 执行与相邻卡收发。查 API 层的函数顺序仍需上文的安装源码，查看客户端延迟则应使用采样外的流式测量。[可复核的设备时间轴](../results/raw/parallel/31b-pp4/trace-events.json.gz) · [未开启 profiler 的逐请求计时](../results/raw/parallel/31b-pp4/probe/requests.jsonl)
