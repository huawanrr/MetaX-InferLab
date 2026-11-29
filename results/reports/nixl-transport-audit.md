# NIXL 直传故障定位与回收覆盖

31B BF16 的 Prefill、Decode 各用两张 C500。设备缓冲实验已完成注册和交接，失败发生在 **Prefill 响应 Decode 的远端 GET、打包返回数据时**。两个生产者 worker 都走了 UCX 的 TCP 软件复制路径并收到 SIGSEGV。两个消费者 worker 随后各记录一次 `NIXL_ERR_REMOTE_DISCONNECT`。原始计数为成功传输 0 字节、失败 2 次，Decode 仍为该次请求返回了错误答案。[当时的请求与计数](../raw/pd/31b-nixl-device/requests/round-1.json) · [从原始 stderr 提取的两个调用栈与日志 SHA-256](../raw/nixl-transport-audit/c500.json)

## 故障在哪一步

1. 两个 Prefill rank 都记录 `kv_buffer_device=cuda, use_host_buffer=False`。NIXL 的实际调用栈来自 wheel 的 `libplugin_UCX.so` 和带哈希名称的 UCX 动态库。这里的 `cuda` 是这套 vLLM/MACA 接口使用的设备名。
2. 两个对应栈都出现 `ucp_get_req_handler → ucp_progress_get_reply → uct_tcp_ep_am_bcopy → ucp_rma_sw_pack_get_reply → ucp_dt_contig_pack → ucp_memcpy_pack_unpack → ucs_memcpy_relaxed`。末端位于 `ucs/arch/x86_64/cpu.h:112`，信号原因为映射地址访问权限无效。这直接定位到发送方正在用 CPU 复制打包数据。结合此次交接的是设备缓冲，最符合现有证据的解释是所选打包路径不能直接读取该设备内存。历史记录没有同时保留传输地址的内存类型查询、协议选择详情和注册映射，无法据此再锁定某一条驱动缺陷或 UCX 选路条件。[脱敏信号记录](../raw/pd/31b-nixl-device/prefill/ucx-failure.txt) · [UCX 源码文件、行号与两次出现次数](../raw/nixl-transport-audit/c500.json)
3. 消费端外部前缀计数增加 601，连接器成功事件与字节均为零。单凭外部 token 增量无法判断传输是否成功。另一次改用主机缓冲并把池上限设为每 rank 2.5 GiB；三轮均返回 42，每轮新增两个成功事件、3,287,285,760 字节和零次失败。两次实验同时改变了 KV 池预算，不能把所有差别归给缓冲位置。[设备缓冲回包](../raw/pd/31b-nixl-device/requests/round-1.json) · [主机缓冲三轮记录](../raw/pd/31b-nixl-host/requests)

## 镜像里实际具备什么

此次只读复核以 `CUDA_VISIBLE_DEVICES=''` 单独加载 NIXL wheel 的 UCP、UCT，查询组件名称，不创建 GPU 上下文或执行传输。UCP 返回 **1.14.0**。八个 UCT 组件均查询成功，包括 `maca_cpy`、`maca_ipc`、`ib` 与 `tcp`；进程映射中实际存在 wheel 的 `libuct_maca.so` 和 `libuct_ib.so`。ELF 中前者依赖 `libmcruntime.so`，后者依赖 `libibverbs.so.1`，当前 `ldd` 没有发现缺失项。系统 SDK 自己的 `ucx_info -v` 同样为 1.14.0，并列出 `--with-maca`，它使用的是 `/opt/maca/ucx/lib` 下的另一组动态库。[组件查询、动态库依赖与哈希](../raw/nixl-transport-audit/c500.json)

复核时 sysfs 列出三个 mlx5 设备，但容器里没有 `/dev/infiniband` 目录，`ibv_devinfo -l` 返回 **0 HCA**。这个环境无法验证 verbs/RDMA 数据路径。组件能够加载也不能证明历史连接实际选择了 MACA IPC，或同机 IPC 本身必须依赖 HCA。历史调用栈已经把当时发生故障的 GET 回复明确定位在 TCP。[当前设备可见性](../raw/nixl-transport-audit/c500.json)

## 失败如何传给调度器

历史 Decode 日志记录 `kv_load_failure_policy='fail'`。镜像 `NixlBaseConnectorWorker._handle_failed_transfer` 在收到失败后记录请求、释放已有 transfer handle 并增加失败计数。**只有 `not self._is_hma_required` 时才把无效块 ID 放入反馈队列。** 对应源代码保留了处理 HMA 失败的 TODO。随后 `get_finished` 把失败请求也纳入已结束接收集合；Scheduler 检查 invalid block IDs 才会走相应的失效和报错分支。这个 Gemma 请求返回了六组块，与其混合 Attention 缓存相符。由此有一条可解释错误回包的源码路径；本次未在崩溃中的进程捕获内部队列，实际请求的逐步状态仍属于推断。[历史策略、探针输出及源码 SHA-256](../raw/nixl-transport-audit/c500.json) · [实际六组块和错误输出](../raw/pd/31b-nixl-device/requests/round-1.json)

CPU 对照直接提取已安装文件中的该方法，用内存队列和模拟句柄替换依赖。同样的调用在普通单组配置下上报 `[10,11]`，在混合两组配置下未上报任何无效块。两组均登记失败请求并各调用一次释放和失败统计。此测试验证条件分支；是否归还真实 GPU 缓存块仍须由服务端的块池观测验证。[只读探针](../raw/nixl-transport-audit/collect.py) · [两组原始输出](../raw/nixl-transport-audit/c500.json)

| 镜像文件 | 本次复核的位置 | SHA-256 |
| --- | --- | --- |
| `v1/nixl/base_worker.py`（连接器目录下） | 291–297 判定 HMA；2058–2100 处理已结束接收；2271–2287 上报失败；2519–2533 返回无效块集合 | `4860f51b6ac3301c243794b7626b5536f6b0ec41204e426ee6b61bc0e1d0bdb7` |
| `v1/core/sched/scheduler.py` | 1761–1770 处理无效块；2040–2048 把失败请求送入错误完成状态 | `4b79ab760c3864af6838d555c01335deea3aac97c9be2be415fa0e5dab32f07e` |
| `config/kv_transfer.py` | 69 定义加载失败策略及默认值 | `64bde41204a5eea02cf2bb886e3479de90d5aab238e0d8a50de488d27edae4be` |
| `v1/nixl/pull_worker.py`（连接器目录下） | 过期路径在 139 行记录计数 | `507fe6bfd994b4b75a624397ffe198adbec18a6a8295f03612fb47bb55a7bf23` |

## 哪些回收路径已经验证

| 场景 | 证据与边界 |
| --- | --- |
| 主机缓冲成功交接 | 三轮均完成，两次 rank 传输计数与答案匹配。成功后的逐块引用计数未采集。[原始记录](../raw/pd/31b-nixl-host/requests) |
| Prefill 给出块号，但 Decode 不来领取 | 约 31.02 秒后过期计数增加 2，符合 TP2 两 worker 的租约处理。实验未观测同一批物理块的空闲计数或下一次复用。[租约实测](../raw/pd/31b-nixl-host/requests/lease.json) |
| 传输期间对端掉线 | 设备缓冲失败时 Decode 两 rank 均记远端断开，客户端收到错误内容。该案例提供了真实错误事件，尚不足以验证所有块归还或用户请求被正确标错。[失败记录](../raw/pd/31b-nixl-device/requests/round-1.json) |
| 客户端主动取消在途 Decode | 既有测试仅让生产者交接过期。服务关闭时的 `cancelled` 与用户主动取消不是同一条路径；本轮没有相应的实时回收记录。[已有验证程序](../../distributed/pd/verify_nixl.py) |

下一次占卡前，先在待验证容器核对 HCA 是否暴露、wheel 组件实际加载情况及运行时版本。调试同机路径时，可单独记录两端内存类型、注册返回状态、最终 transport 和协议，并用一个小块做端到端内容核对。区分 MACA IPC 和 RDMA 能力后再扩大到模型。要验证客户端取消，可优先用已通过的主机缓冲方案，关联一个请求的中断时点、未完成 transfer、两端块池及租约，随后确认相同池可服务另一条请求。对混合缓存的失败策略，验收应检查调用方收到明确失败或取得等价重算结果。本次没有改动厂商文件。
