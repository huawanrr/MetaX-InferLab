# Mooncake 在 32K 四并发超时后的接收状态

31B 的 2P2D 服务在 `32768:512:4` 热身时，有两个请求未等到 P 侧 ready。P 的两个 TP rank 对这两个请求各记录一次超时，D 的两个 rank 均记录同一错误。八个相关进程使用默认 480 秒期限，D 的实际加载失败策略为 `fail`。06:11:12 UTC 的快照显示 D 侧运行 0、等待 2、累计 error 完成数 0。快照记录的是队列总数，未导出两个请求各自的内部状态。[事故摘要与输入证据指纹](../raw/mooncake-failure-audit/incident.json)

## 一个失败回复如何走到调度器

| 位置 | 当前安装版本的行为 |
|---|---|
| P 等待与 D 接收 | P 在 `mooncake_connector.py:1275–1295` 返回 `FINISH`，并在 `err_reqs` 列出超时请求。D 的 `process_pulling_result` 仅对 `ok_reqs` 递减计数并上报接收结束。错误分支只写日志，本分支的接收失败计数也不增加。D 收到 `FINISH` 即结束接收循环。 |
| Worker 和 TP 汇总 | Mooncake 继承的 `get_block_ids_with_load_errors()` 返回空集。每个 worker 轮询接收完成和失效块两个接口；TP 汇总器按预期 rank 数确认接收完成，对各 rank 的失效块取并集。在这里两种信号都是空的。 |
| 调度器 | `_try_promote_blocked_waiting_request` 检查 `finished_recving_kv_req_ids`。没有终结信号时，等待远端 KV 的请求本轮不能恢复调度。加载失败策略由失效块触发；当前回复无法触发已配置的 `fail`。单独补发“接收完成”也会出错，调度器会将这批 KV 作为可缓存的有效内容处理。 |

CPU 重放直接执行安装源码中的方法体，覆盖 Mooncake 成功和失败、NIXL、双 rank 汇总、调度器提升与单组/多组块查找，共 16 个分支用例。两子任务中即使一个成功、另一个失败，接收完成集合仍为空。CPU 结果与现场等待现象相符。P 最初为何未及时 ready，以及 D 各请求的最终页归还时刻，还需逐请求或页级证据。[逐项结果、源码 SHA-256 和行号](../raw/mooncake-failure-audit/branch-observations.json) · [CPU 重放脚本](../raw/mooncake-failure-audit/replay.py)

D 的 ZMQ 接收期限为 480+60 秒，已收到 `FINISH` 的协程会退出，随后不会在该协程中触发第二次超时。P 的过期扫描回收发送方块；D 的元数据在第一次分配时已把 `do_remote_prefill` 设为假。这些路径没有安排 D 重新拉取。代理对后端的 HTTP 请求未设置超时，外层测量客户端另有 socket 超时。客户端中断可以结束外层等待；调度器在收到接收终结信号之前会推迟释放等待中的 D 块。[客户端与服务配置](../../distributed/pd/run_sweep.sh) · [代理源码指纹](../raw/mooncake-failure-audit/incident.json)

## 最小修复与验证范围

NIXL 在普通单组场景同时上报失败请求 ID 和失效块。需要混合 KV 分配时，`_handle_failed_transfer` 显式跳过失效块入队；当前调度器的失效块定位也只解包一组块，CPU 输入两组会得到 `ValueError`。31B 使用滑窗和全局 KV 组，复制单组做法不足以支持本例。[NIXL 与调度器的分支对照](../raw/mooncake-failure-audit/branch-observations.json) · [31B KV 分组](../../docs/03_kv_cache.md)

现场使用的 `fail` 策略可以先做请求级修复。D 侧将失败请求 ID 送到调度器，同时跟踪各 rank、各拉取子任务何时已停止写入。失败请求返回显式错误，所有写入结束后只回收一次，迟到或重复的成功通知不能把失败改回成功。若要支持 `recompute`，还须按 KV 组和页长识别有效前缀并回退计算进度。后续实机验证可在独立测试服务上覆盖两 rank 都失败、部分成功后失败、客户端先断开三种情形，逐项核对请求结局、D 队列与块占用回落、新请求恢复，以及健康对照的输出。本次仅审计原有实现。
