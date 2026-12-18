# 基线与性能优化记录

每轮沿用冻结的模型、软件和硬件来源，记录执行命令、原始失败、修改理由、数值验收和性能结果。算子计时与完整请求分别核对。本文把已完成的实验和正在验证的候选串起来，详细样本保存在对应专题中。[官方实现清单](baseline-inventory.md) · [环境与模型版本](../../docs/01_hardware.md)

## 已完成的对照

| 实验 | 基线与改动 | 实测结果 | 命令与原始证据 |
| --- | --- | --- | --- |
| TP2 卡对与 NUMA 映射 | 同一兼容内核、31B BF16 compiled，串行 01/03/21/23，512/8K 输入、128 输出、并发 1，每组完整三轮 | SYS 相对 NODE 的整请求耗时为 −0.066% / +0.137%，未形成换卡优化依据。32 条性能请求输出逐对相同，固定八题均 7/8。首组首次编译且实际 KV 池较小；记录线程实际亲和和主机页分布，未做主动绑核消融 | [命令、启动差异与结果](tp2-topology.md) · [377 份原件和独立重放](../raw/topology/tp2-pairs/README.md) |
| 31B Attention 兼容调整 | 冻结的官方 Triton 实现在 512 维头上遇到资源限制；本仓副本将 tile 限为 16，流水级设为 1 | 兼容版本通过分页数值对照并支持真实服务。官方原版没有可用的服务性能值，因此后续参数优化以该已验证版本作为运行基线 | [原始失败与后端核对](../../docs/04_attention.md) · [生成脚本](../../scripts/c500_triton_attention/prepare.py) |
| RMSNorm | 官方 mcoplib 与 TileLang，BF16、8192×2816，候选使用 128 线程 | 算子中位数 167.44 → 92.92 µs。接回 26B 的 512 输入、8 输出请求后，中位数 540.64 → 542.66 ms，尚无可确认的请求提速 | [完整命令、硬件计数与真实请求](../../docs/05_kernel_optimization.md) |
| 等长专家 GEMM | 同一组 NK 权重，官方逐专家接口与 strided batched GEMM | 8 个专家、各 128 行时 504.56 → 40.31 µs。适用条件是等长专家输入；真实服务由 TritonExperts 调度，BF16 GEMM 的设备符号为 MCTlass | [输入、参考、设备事件和复现](../../docs/05_kernel_optimization.md#专家矩阵乘怎样利用整张卡) |
| FP8 KV 容量与抢占 | BF16 权重，改变 KV 存储精度，固定每卡预算 | 约 28.62 GiB 的池容量估算翻倍。每卡 64 MiB 的压力实验中，抢占 6 → 0，重复计算位置 1002 → 0；充分热身的小批吞吐接近 | [服务命令和逐请求结果](kv-dtype-serving.md) · [抢占轨迹](../../docs/03_scheduler_preemption.md) |
| FP8 KV 缩放 | 单位比例、独立提示校准的逐层比例、原生逐 token/head 比例 | 相同 2048 个参考位置上，NLL 分别为 5.6894、5.6152、5.6626，BF16 为 5.5004。校准减小了本样本的损失差距，吞吐尚未在这组对照中测量 | [四组实际命令、scale 读回和分数](kv-scales.md) |
| PP2 分层 | 31B 的 30+30 与 36+24，固定提示、缓存预算和输出长度，补充独占机器的均分复测 | 四并发的结果随输入长度和运行轮次变化。512 输入下 36+24 吞吐较高，2048 输入下较低。两组独占长输入均无抢占 | [全部逐波数据、实际层区间和启动命令](pp-partition.md) |

## 报错与处理记录

| 现场问题 | 原因证据与处理 | 验证状态 |
| --- | --- | --- |
| 31B 官方 Triton 启动失败 | 保留资源限制的原始错误，生成受版本散列约束的局部模块副本，缩小 512 维 tile 并设单流水级 | 兼容后通过数值与真实请求。两处参数对性能各自的影响进入下一轮单变量验证。[后端对照](../../docs/04_attention.md) |
| 当前镜像拒绝 `--calculate-kv-scales` | 实际解析器返回 2，源码配置没有该字段。固定逐层校准由实验 Worker 安装，动态组使用镜像原生 `fp8_per_token_head` | 四组均完成 16 个固定窗口，并核对实际比例值和历史对照分数。[错误原件](../raw/kv-scales/cli-check.txt) · [实现与复现命令](kv-scales.md) |
| NIXL 设备缓冲发生远端断开并返回错误内容 | 两个 Prefill rank 在 UCX/TCP 响应 GET 的 CPU 复制路径崩溃。已核对库版本、设备可见性及 Hybrid KV 失败上报分支 | 已完成故障定位和 CPU 分支验证。既有主机缓冲方案成功，设备直传修复仍待实机验证。[错误栈、源码散列与可复核探针](nixl-transport-audit.md) |
| Mooncake 32K 四并发等待 P ready 超过 480 秒，错误后请求继续等待 | 两个 P rank 和两个 D rank 对同两个请求记录错误。D 的失败分支未向调度器上报终结或失效信息，已配置的 `fail` 策略未触发。保存现场后有界结束失败客户端，最后一组使用原生 `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=1800` 在干净服务重试 | 延长等待后预热与三轮正式测量全部通过。16 个 CPU 源码分支已复核，错误传播缺口仍未修复。[故障现场与修复范围](mooncake-failure.md) · [重试实际结果](pd-long-context.md) |
| PD 重启前暂时误报端口占用 | 旧预检只做裸 `bind()`；无监听的端口在连接回收阶段仍可能拒绝绑定。预检改为与服务一致的 `SO_REUSEADDR` 加 `bind/listen`，保留首次失败及修正后的现场 | 修正后启动成功；已占用的监听端口仍会被拒绝。[预检修正与复现](pd-long-context.md#32k-四并发首次失败和重试) |

## 已完成的 PD 长上下文对照

31B 的 TP4 与两组 TP2 的 2P2D 使用相同的六个负载格。2K、8K、32K 输入分别配 128 输出/并发 1 和 512 输出/并发 4，每格保留一波预热和三波正式请求。两臂各 45 个正式请求、19,584 个输出 token，输入哈希逐对一致。PD 的 Decode 共取得 645,120 个外部提示 token，本地重算及缓存命中为零。32K 四并发的三个有效正式波次为 948.19、948.36、948.24 秒。[运行入口](../../distributed/pd/run_sweep.sh) · [全部结果与原件](pd-long-context.md)

32K 四并发下，TP4 与 PD 的输出吞吐分别为 3.751、2.160 token/s，首 token 中位数为 278.64、537.68 秒；客户端单 token 间隔 P99 为 9884.72、176.47 ms。六格中没有出现 PD 吞吐反超，长输入并发时则减少了流式输出的长间隔。算力分配、调度与交接共同变化，这个结果不能单独量化网络开销。

矩阵后完成断流、恢复和四条不同算式的并发检查。独立日志服务取得了与 SSE ID 匹配的 Decode API 取消提交日志，观察窗口内队列与 KV 使用率回到基线，恢复题及并发题全部正确。当前仍没有逐请求的 EngineCore 执行或物理页释放回执。[取消与恢复的证据范围](pd-active-cancel.md)

## 31B 长 Prefill 的分块实验

四卡 TP4 eager 的 8K 输入、2 token 输出设备采样中，四个 rank 均将 300/300 次 Attention 调用关联到实际 kernel，Attention 占每卡所有 kernel 活跃时间的 86.11%–88.04%。较少的 10 层全局 Attention 在四个分块中累计耗时 5.264–5.305 秒，50 层滑窗合计 4.614–4.816 秒。这组设备采样据此优先测试全局路径。[四卡原件、分母和复算命令](attention-prefill.md)

| 单卡尝试 | 现场结果 | 后续改动 |
| --- | --- | --- |
| 将全局层的 `TILE_SIZE` 从 16 改为 32，保留单流水级 | 第一次独立调用无法从当前 vLLM 配置推导 KV 布局。显式导出 `VLLM_KV_CACHE_LAYOUT=NHD` 后，基线在 Q17 / KV257 正常执行。候选编译要求 81,920 字节共享内存，超过 C500 的 65,536 字节上限，未得到候选耗时 | 保留 `TILE_SIZE=16` 和已验收的页布局，测试改变 query 方向分块。[两次运行命令和错误](../raw/attention-prefill/micro-tile32/attempts.tar.gz) · [原始错误值](../raw/attention-prefill/micro-tile32/tile32.json) |
| 将 `BLOCK_M` 从 16 提至 32，8:1 的 Q/KV heads 使 `BLOCK_Q` 从 2 变为 4 | 10 个 GPU 用例通过，两臂数值最大绝对差为 0。Q=2048、KV=2048/8192/32768 时，单次调用的 stream event 中位耗时减少 9.92% / 15.00% / 15.52%。同一分支在 Q17 和混合短 Q 上增加 53.03% 和 39.04% | 服务候选 `blockm32_q2048` 将最大 Q 长度守卫从 `>1` 收窄至 `==2048`，让短形状继续使用基线分支。已在相同编译模式下完成无 profiler 的服务对照，详见下文。[逐轮数据和数值验收](../raw/attention-prefill/micro-blockm32/verification.json) · [服务参数和运行说明](../../kernels/attention_prefill/README.md) |

窄守卫另完成 38 个 CPU 分派用例和 8 个单卡 GPU 用例。七个回退形状的编译哈希与基线一致，两种短形状的计时范围与基线重叠。唯一启用新分块的 Q=KV=2,048 从 34.8877 降至 31.5308 ms，编译哈希与宽守卫相同。八组 BF16 输出均与基线逐元素一致。KV=8K/32K 的窄守卫已核对分派，单卡长形状的实测数字来自前一轮宽守卫，四卡请求另用同一编译模式完成对照。[窄守卫 GPU 实测](../raw/attention-prefill/micro-blockm32-q2048/verification.json) · [独立 CPU 检查](../raw/attention-prefill/micro-blockm32-q2048/independent-cpu/README.md)

实测的单卡入口均以 `CUDA_VISIBLE_DEVICES=0` 运行，第二个位置参数 32 指全局 KV kernel 页长。每次用新的输出目录。tile32 的旧命令省略候选名（该版默认 tile32），完整命令行和当时的源码分别保存在归档。下面两段复现 tile32 与宽守卫；窄守卫单卡验证使用参数 `32 blockm32_q2048 smoke`。[窄守卫实际命令与源码](../raw/attention-prefill/micro-blockm32-q2048/attempt.tar.gz)

```bash
cd /data/MetaX-InferLab/repo
tile_run=$(mktemp -d /data/MetaX-InferLab/runs/attention-tile32-repro-XXXXXX)
CUDA_VISIBLE_DEVICES=0 bash kernels/attention_prefill/run_benchmark.sh "$tile_run/run" 32 tile32
```

```bash
cd /data/MetaX-InferLab/repo
block_run=$(mktemp -d /data/MetaX-InferLab/runs/attention-blockm32-repro-XXXXXX)
CUDA_VISIBLE_DEVICES=0 bash kernels/attention_prefill/run_benchmark.sh "$block_run/run" 32 blockm32
```

服务对照保持基线与守卫版本双方一致的 compiled 模式，重新测量两边的 8K、32K 负载和八题质量。历史 31B 短请求基线启用了 `VLLM_COMPILE` 和 `FULL_AND_PIECEWISE`，此前长 PD 实验采用 eager。上述单卡时间和四卡 eager 的设备占比都不能直接折算为 compiled 请求的 TTFT 提升。[历史编译配置](../raw/baselines/31b-tp4/stdout.excerpt.txt) · [具体实验余项](remaining-tests.md)

首次 compiled 基线在图捕获完成后、服务健康就绪前出现 rank 0 无栈退出。驱动返回 1，端口与四卡成功释放，没有请求进入性能或质量统计。事后可见 cgroup 的 OOM 计数为 0，退出原因仍未知。用相同服务参数重试，开启 Python 原生故障处理器并在启动期间只读观察自有 worker；基线于 08:05:34 UTC 就绪，之后两臂均完成全部请求并释放端口和四卡。首次曾编译并写入 AOT 缓存，成功重试的两臂直接复用了同一缓存；该启动状态差异不等于已定位或修复退出原因。[40 份失败现场原件](../raw/attention-prefill/serving-compiled-initial-failure/artifact-manifest.json) · [启动、图捕获与停止的证据边界](attention-prefill.md#四卡-compiled-服务的启动记录)

四卡 compiled TP4 基线与窄守卫各测 8K、32K 输入，固定生成 128 token、并发 1，每种长度各预热一次后正式测三次。以两臂各自中位数计算，8K 的 TTFT 从 11.497 降至 10.755 秒（−6.45%），完整请求时间从 19.699 降至 18.968 秒（−3.71%）；32K 的 TTFT 从 109.978 降至 97.147 秒（−11.67%），完整请求时间从 126.194 降至 113.396 秒（−10.14%）。TPOT 两组均略增。16 次性能请求本地缓存命中与外部 KV 均为零，八对输入和输出 token 均相同。独立八题两臂同错 follow，均为 7/8，全部 220 个参考位置的对数概率一致。运行顺序固定为先基线、后候选，首次未就绪的启动记录排除在性能对照之外。[实际启动和两臂回收](../raw/attention-prefill/serving-compiled/artifact-manifest.json) · [原始 SSE 与逐对独立复算](../raw/attention-prefill/serving-compiled/independent-replay.json) · [专题及口径](attention-prefill.md#四卡-compiled-服务的配对结果)

### 第二轮单卡优化，直接累加 PV

用已经过四卡服务验证的窄 M32 守卫作控制，保持分块和 launch 参数，将重标定后的旧 FP32 输出作为 PV 矩阵乘的累加初值。固定 Q=2,048 时，2K/8K/32K 三组单卡加速比分别为 1.583×、1.590×、1.586×；32K 单次调用中位耗时从 870.739 降至 549.119 毫秒。12 个测试用例通过 FP32 参考容差，32K 形状有 39,894 个 BF16 输出元素与控制不同。真实 IR 显示 PV 从零初值改用旧累加值，编译元数据的每线程静态私有内存从 1,164 降至 1,072 字节。缺少动态 spill 和流量计数，暂不能据此解释全部加速。首次 SSH 复用在命令分发前失效，重新连接后成功运行单卡微基准。随后用同配置服务复验，并加入自然文本覆盖完整 Prefill 分块。[实际命令、报错与完整原件](../raw/attention-prefill/micro-pvacc-q2048/README.md) · [编译证据与数值边界](attention-prefill.md#第二轮单卡实验改变-pv-的累加顺序)

### 第二轮四卡验证，保留窄 M32 基线

执行 `run_serving_compare.sh "$scratch/run" compiled pvacc_q2048 candidate-first "$scratch/samples.json"`，数据和模型校验、环境变量及完整命令见原件说明。先 PV，后窄 M32；两臂共 16 次性能请求，32K 首 token 中位耗时从 97.164 降至 70.775 秒（−27.16%），墙钟从 113.404 降至 87.004 秒（−23.28%）；8K 对应降幅为 15.60% 和 8.72%。两端缓存命中为零，正式六对输入中有四对的输出 token 出现分叉。[实际命令与固定输入](../raw/attention-prefill/serving-pvacc-q2048/README.md) · [逐轮独立 SSE 复算](../raw/attention-prefill/serving-pvacc-q2048/independent-replay.json)

固定八题均为 7/8，220 个参考位置的平均 NLL 从 0.065164 升至 0.069820。另用四篇各 4,096 token 的同一自然文本逐位置打分，1,024 个位置的平均 NLL 从 7.191674 升至 7.282900 nats/token，平均绝对变化 0.351502，最大 9.643860。四段贪心输出均分叉。每条自然文本的两个完整分块均有四卡实际目标 launch 回执。保留窄 M32 作为服务基线；PV 的速度收益和长文质量代价共同记入候选记录。两臂均已正常回收。[长文标量与分叉](../raw/attention-prefill/serving-pvacc-q2048/long-quality-scalar-comparison.json) · [专题与测量范围](attention-prefill.md#第二轮四卡服务pv-提速伴随长文质量变化)

### 第三轮单卡优化，M32 保留算式并使用八个 warp

执行 `CUDA_VISIBLE_DEVICES=0 bash kernels/attention_prefill/run_benchmark.sh "$scratch/run" 32 warps8_q2048 smoke-long`。候选只改变原 Q2048 全局分支的 warp 数，11 个 GPU 用例的全部 BF16 位模式与窄 M32 一致。2K、8K、32K 的单层事件中位耗时分别减少 12.41%、13.37%、13.47%。随后使用同 compiled 配置、三轮真实请求及同四篇长文验证服务收益。单卡脚本正常退出，四卡均确认无残留进程。[完整单卡记录](../raw/attention-prefill/micro-warps8-q2048/README.md)

扩展服务客户端时，本机首次使用 `python -P .../check_serving.py`，因该检查脚本依赖同目录导入而报 `ModuleNotFoundError: serving_compare`。改用 `python kernels/attention_prefill/check_serving.py` 后通过 56 个完整 SSE 流、40 个配对重放、两种错误基线拒绝及故障/回收检查。这是本机检查入口的调用错误，未发生在 GPU 服务。长文客户端另外验证实际编译 warp 数，目标之外的调用须在两臂配对一致。

### 第三轮四卡验证，收益与数值一致性同时通过

执行 `run_serving_compare.sh "$scratch/run" compiled warps8_q2048 candidate-first "$samples"`。32K 首 token 中位耗时 97.147 → 92.516 秒，整条请求 113.363 → 108.739 秒，分别降低 4.77%、4.08%；8K 降幅为 2.85%、1.84%。八对性能输出全部相同，固定八题同为 7/8、220 个参考概率完全相同；四篇长文的 1,024 个 NLL 和四段续写也完全相同。两臂目标全局层实际编译参数 4 → 8 warps，窗口层保持 4。服务正常退出并释放四卡。[命令与原件](../raw/attention-prefill/serving-warps8-q2048/README.md) · [完整结果及范围](attention-prefill.md#第三轮四卡验证8-warps-作为下一轮对照)

本范围下一轮优化以 `warps8_q2048` 为起点。PV 累加候选继续单独保留。8-warps 服务仍缺并发 4 和更广泛语料验证。静态编译资料显示算式保留、每线程私有存储和读写调用点有所下降，尚无动态流量或占用率证据。[微核编译解释](../raw/attention-prefill/warps8-codegen/README.md) · [真实服务编译核对](../raw/attention-prefill/warps8-serving-codegen/README.md)

### 编译态服务的 H256 滑窗层

对当前全局 8-warps 版本独立采样了一条 8K 输入、2 token 输出的四卡请求。960 个逐层 Prefill 调用全部关联到设备 kernel，滑窗层占单卡全部 kernel 活跃时间的 44.36%–46.37%。首次从默认 Triton 缓存取编译文件时遇到 `FileNotFoundError`；根据各个 worker 的启动日志定位 AOT 缓存后，成功取回四个 rank、两种头维度的 56 份文件。错误发生在采样完成后的导出阶段。[原始命令、报错与恢复记录](../raw/attention-prefill/profile-compiled-warps8/README.md)

执行 `CUDA_VISIBLE_DEVICES=0 bash kernels/attention_prefill/run_window_benchmark.sh "$scratch/run"`，只把完整 H256 滑窗块的 warp 数从 4 改为 8。五种 KV 长度的单卡耗时增加 18.22%–18.52%。给同一命令追加 `window_warps2_q2048`、`window_stage1_q2048`、`window_stage2_q2048`，每项在新的运行目录独立做三轮交错计时。2 warps 使耗时增加 0.95%–1.98%，2 stages 降低 14.77%–14.98%，1 stage 降低 40.74%–41.84%。例如 8K 的 1-stage 对照为 24.977 → 14.548 毫秒，每块共享内存从 58,368 降至 25,600 字节。四组共 36 个设备用例的 BF16 输出全部逐位相同，选 1 stage 进入正式服务对照。[五种长度、全部命令及原件](window-attention.md)

执行 `run_window_serving.sh "$scratch/run" window_stage1_q2048 "$samples" candidate-first`。每 rank 固定 36 GiB、58,982 个 KV 块。8K 首 token 从 10.445 降至 8.400 秒，整请求从 18.682 降至 16.633 秒。32K 分别从 92.518 降至 83.875 秒、108.737 降至 100.105 秒。八对性能流输出完全一致，八题同为 7/8，220 个参考分数、长文的 1,024 个参考分数与四段贪心续写均一致。两臂退出并释放四卡。在本次 TP4 BF16 编译态、并发 1、2,048-token 分块的 8K/32K 负载采用 1-stage 基线；先候选后控制的顺序效应仍在测量内。[运行命令及范围](window-attention.md) · [逐波原件](../raw/attention-prefill/serving-window-stage1/README.md) · [独立复算](../processed/window-serving-stage1.json)

服务结束后的首次编译文件导出错误地寻找 `doc-1`，报 `FileNotFoundError`。根据四个实际文章编号 0、5、9、14 重新定位观察文件。服务性能测量和长文质量校验已在导出前通过。[报错与编译产物核验](../raw/attention-prefill/window-stage1-serving-codegen/README.md)

### 四请求混合批次的滑窗流水级

在 `window_stage1_q2048` 上执行 `run_concurrency_probe.sh`，一波热身后对 8K 输入、128 输出的四并发请求做一次独立分派诊断。每 rank 的 850 次 H256 Prefill 调用中，旧守卫命中 200 次。另有 500 次属于三种总 Q 为 2,048 的混合批次，包含一个近满 Prefill 块和一到三个单 token 查询。首次诊断在启动期因观察器的 `layer` 透传问题主动中止，常规退出超时后回收了已核验的自有进程。修复后重跑成功。[诊断原件与恢复记录](../raw/attention-prefill/c4-stage1-probe/README.md)

用 `run_mixed_benchmark.sh` 比较严格冻结的两份模块。首测的 `softcap=0.0` 导致控制编译键与实机不符，按实际服务整数 `0` 修正后，20 组用例零 BF16 位差，9 组目标耗时降低 40.61%–42.29%。在 `run_mixed_serving.sh` 的三轮正式四并发对照下，整波耗时 55.031 → 49.672 秒，输出吞吐 9.304 → 10.308 token/s，质量配对全同。后置观测在每个 rank 找到 200 个实际目标调用，其编译键与微测一致。两臂均释放四卡。[微测原件](../raw/attention-prefill/c4-mixed-micro/README.md) · [四卡服务结果和复现](mixed-window-attention.md)

### Mooncake 的生产端滑窗与四次交接

在 31B BF16、eager、两卡 Prefill 加两卡 Decode 的部署里，先采样两张生产卡。每个 rank 的 H256 调用有 16 个 Q 头、8 个 KV 头和头优先的交错页。按实测形状重建单卡对照，四种 KV 长度的内核耗时下降 43.12%–43.49%。服务固定每卡 23 GiB KV，生产端符合条件的分块从 3 个流水级改为 1 个。8K 输入、128 输出的单请求首 token 由 22.060 降至 17.877 秒。首次基线的自然样本导入失败，修正后重新完成整组。[单请求实验、失败记录与命令](pd-window-stage1.md)

沿用两份生产端实现，同时发出四条请求。三波最慢首 token 的中位数从 87.973 降至 71.293 秒，第四次 KV 交接提前 16.679 秒。12 对正式请求和四篇自然续写的输出全部一致。后置采样中，每张生产卡的 16 步均为单序列完整分块，800 次目标调用全部命中。已在单请求与四并发的这两组 8K 负载采用该配置。[四并发完整报告](pd-window-stage1-c4.md) · [双 rank 原件与复算](../raw/pd/window-stage1-c4/)

### 专家 GEMM 的下一步边界

只读复核了实际镜像的九个源码文件，并从已有的六份 EP2/EP4 trace 重算设备区间。EP4 的真实专家分支包含 `2816→1408` 的 gate/up 投影、门控激活、`704→2816` 的 down 投影和路由加权求和。此前等长微基准的单次 `2816→704` 投影没有涵盖这些步骤，也没有包含动态重排成本。

在已有两条 15:2 短请求采样中，MCTlass 专家 GEMM 占 EP4 各卡 kernel 活跃时间的 3.75%–5.46%；以首末 kernel 的时间跨度为分母时为 1.43%–1.50%。这些比例不能外推长 Prefill。下一步若选择专家方向，先采集 DeepEP 已有的 CPU 有效行数、原始 token 映射及对齐后的槽数，再以完整专家分支为单位比较。当前 trace 尚不包含逐专家行数。[源码散列、复算命令、分母与限制](../raw/moe-profile/expert-path-audit.json) · [原始设备记录](../../docs/07_moe_trace.md)
