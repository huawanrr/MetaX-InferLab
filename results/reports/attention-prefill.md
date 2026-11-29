# 31B 长提示的 Attention 设备时间

当前已测单并发长提示配置采用窄 M32 的 **8-warp 版本**作为下一轮优化对照。它相对新启动的窄 M32 将 32K 首 token 延迟再降低 4.77%、整条请求耗时降低 4.08%，本轮所有生成结果和参考概率均相同。PV 累加候选速度更快，但在固定自然文本上出现 NLL 上升和续写分叉，继续保留为实验候选。[最新配对结果](#第三轮四卡验证8-warps-作为下一轮对照)

在同一套四卡 TP4 编译配置上，只为完整 2,048-token 全局 Attention 查询块启用新的分块。8K 输入的首 token 中位等待由 **11.497 降至 10.755 秒**，32K 由 **109.978 降至 97.147 秒**。两种长度均生成 128 个 token；性能请求逐 token 相同，八题质量评测两臂均为 7/8。[配对服务测量](#四卡-compiled-服务的配对结果) · [逐请求独立复算](../raw/attention-prefill/serving-compiled/independent-replay.json)

## 基线设备采样

Gemma 4 31B-it 在四张 C500 上以 TP4、BF16、eager 运行。输入 8,192 个 token，续写 2 个 token。四个 rank 各有 300 次采样范围内的 Attention 调用，四份完整时间线均将 300/300 次调用关联到实际设备 kernel。Attention 占每卡全部设备 kernel 活跃时间的 **86.11%–88.04%**。该占比描述这一条开启 profiler 的请求；服务吞吐和候选配置的收益需用关闭 profiler 的配对测量另算。[逐 rank 关联结果](../raw/attention-prefill/profile/attached-kernels.json) · [本地 CPU 独立复算](../raw/attention-prefill/profile/cpu-verification.json)

| TP rank | 全局 Attention Prefill，秒 | 滑窗 Attention Prefill，秒 | 单步 Decode Attention，秒 | 全部关联 Attention 活跃，秒 | 所有设备 kernel 活跃，秒 | Attention 占比 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 5.305 | 4.652 | 0.0447 | 10.002 | 11.547 | 86.62% |
| 1 | 5.300 | 4.816 | 0.0446 | 10.160 | 11.540 | 88.04% |
| 2 | 5.276 | 4.624 | 0.0445 | 9.944 | 11.482 | 86.61% |
| 3 | 5.264 | 4.614 | 0.0445 | 9.923 | 11.523 | 86.11% |

同一条 8K 输入在每个 rank 上经历四个 2,048-token 的 Prefill 分块。每个分块经过 10 层全局 Attention（head dimension 512、每 rank 8 个 Q heads、1 个 KV head）和 50 层滑窗 Attention（head dimension 256、每 rank 8 个 Q heads、4 个 KV heads、左窗 1,023）。因此每个 rank 的采样包含 40 次全局 Prefill、200 次滑窗 Prefill，以及在 KV 长度 8,193 时 10 + 50 次 Decode 调用。虽然全局层数较少，四个分块合计仍占每卡 5.264–5.305 秒。滑窗合计 4.614–4.816 秒。设备缓存视图的页长分别为 32 和 16，完整形状与块表参数可逐次复核。[worker 原始调用与实际安装层](../raw/attention-prefill/profile/attention-calls/)

每个 worker 用同一 CPU 线程内的标记范围识别 Attention 发起的设备 launch，再按实际 correlation ID 关联 kernel。表中活跃时间对同一 rank 的设备 kernel 区间求并集，跨 stream 同时执行的部分只计一次。两列 Prefill 是对应头维和各分块长度的设备活跃时间，Decode 列只含 `max_seqlen_q=1`。四个 rank 并行工作，各行不能相加作为请求时长。窗口内还包括其他算子、调度与主机等待，分母仅取设备 kernel 的活跃区间。[实际关联源码](../raw/attention-prefill/profile/source/profile_report.py) · [四份完整 trace](../raw/attention-prefill/profile/trace/)

服务先用固定输入热身一次，再用独立 cache salt 对相同输入单独采样。两次请求均实际生成 2 个 token。正式采样请求的客户端 TTFT 为 11.562 秒、端到端为 11.679 秒。每个 worker 的原始调用文件含热身与采样共 600 行，其中 300 个标记位于 profiler 窗口。执行时四个 worker 都加载基线 Triton 模块，SHA-256 为 `940912ee3e65cdd6efd72b327e8be7ffc397eb6bf0db3e8bb78d82d8703d0fb6`。该轮同时生成了 tile32 候选源码，表内数据全部来自基线。07:31:57 UTC 已确认服务端口和四卡释放。[请求、盐及实际 token 数](../raw/attention-prefill/profile/requests/requests.json) · [实际启动命令](../raw/attention-prefill/profile/server/command.sh) · [两份生成模块的清单](../raw/attention-prefill/profile/modules/manifest.json) · [回收记录](../raw/attention-prefill/profile/release.json)

### 用保存的 trace 在 CPU 上复算

归档保留 55 个原件及 SHA-256，四份 `.pt.trace.json.gz` 以原始压缩字节保存。每份包含 7,022 个 device kernel 事件，每个事件均保留 pid、tid 和正的 launch correlation ID。源码、环境、完整 stdout/stderr、输入、worker 记录与 trace 均可按清单定位；两份运行时生成的 Python 字节码仅登记摘要。下列命令以新目录保存结果，可在仓库根目录执行。[归档及路径映射](../raw/attention-prefill/profile/artifact-manifest.json)

```bash
profile=results/raw/attention-prefill/profile
out=$(mktemp -d)
python -B "$profile/source/profile_report.py" --worker "$profile/attention-calls" \
  --trace "$profile/trace" --ranks 4 --output "$out/attached-kernels.json"
python -c 'import json, sys; a, b = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:]); assert a == b' \
  "$out/attached-kernels.json" "$profile/attached-kernels.json"
```

## 单卡微基准怎样选择分块

先在 C500 上尝试将 512 维全局 Attention 的 `TILE_SIZE` 从 16 提至 32，保留单流水级。第一次调用因微基准没有建立当前 vLLM 配置而中断。启动器显式设置与四卡实机视图相符的 `VLLM_KV_CACHE_LAYOUT=NHD` 后，基线顺利执行，但候选在 Q 长 17、KV 长 257 的首个形状就触发 `OutOfResources`。基线需 49,152 字节共享内存，候选需 81,920 字节，设备上限为 65,536 字节。tile32 未产生可比较的计时，长形状也未启动。[配置错误](../raw/attention-prefill/micro-tile32/config-missing.json) · [候选编译错误与原始参数](../raw/attention-prefill/micro-tile32/tile32.json) · [两次运行与完整源码](../raw/attention-prefill/micro-tile32/attempts.tar.gz)

第二次保留 `TILE_SIZE=16` 和单流水级，将 `BLOCK_M` 从 16 提至 32。对这里的 8 个 Q heads / 1 个 KV head，派生的 `BLOCK_Q` 从 2 变成 4。候选使用的共享内存恰为设备上限 65,536 字节。在 Q 长 2,048 时，发射网格从 1,025 × 1 变为 513 × 1。以下五组是广泛匹配 `max_seqlen_q > 1` 的 blockm32 实际命中的形状，单位为单次调用毫秒，变化按候选中位数除以基线中位数减 1 计算。[短形状原始计时](../raw/attention-prefill/micro-blockm32/smoke.json) · [长形状原始计时](../raw/attention-prefill/micro-blockm32/long.json)

| Q 长度 | KV 长度 | 基线 ms | blockm32 ms | 耗时变化 |
| --- | --- | ---: | ---: | ---: |
| 17 | 257 | 0.503 | 0.769 | +53.03% |
| 1、33、17（同批） | 257、193、68 | 0.558 | 0.775 | +39.04% |
| 2,048 | 2,048 | 34.878 | 31.419 | −9.92% |
| 2,048 | 8,192 | 233.498 | 198.465 | −15.00% |
| 2,048 | 32,768 | 1,030.259 | 870.397 | −15.52% |

每组先热身 3 次，再测 8 轮，每轮在相同 KV 上连续调用 3 次，用设备 stream event 计时并除以 3。前后各四轮交换两种实现的顺序。另有每个实现一次独立的 profiler 调用。10 个正确性用例全部通过，其中五个命中新分块，其余覆盖滑窗、Decode 或其他页长的回退。十组输出的两臂最大绝对差均为 0，对 FP32 参考的最大相对 L2 为 0.002239。这些数字描述已测形状和单卡算子。[逐轮、单次 kernel 及数值验收](../raw/attention-prefill/micro-blockm32/verification.json) · [实际命令与源码](../raw/attention-prefill/micro-blockm32/attempt.tar.gz)

三种长形状的时间下降，两种短形状却出现明显回退。因此将 `blockm32_q2048` 限定在 `max_seqlen_q == 2048` 且满足原有 BF16、512 维全局层、页长 32 等条件时启用。守卫检查本次调用中单条序列的最大 Q 长度。独立 CPU 对照执行了 38 个分派用例，宽守卫命中 16 个，窄守卫命中 7 个。Q 长 2,048、KV 长 2K/8K/32K 时，两种守卫发起相同的 Triton 调用；两条各 1,024 的序列同批时则走基线。[38 组分派记录](../raw/attention-prefill/micro-blockm32-q2048/independent-cpu/README.md)

窄守卫的单卡验证通过 8/8 个形状，八组 BF16 输出与基线逐元素一致。七组回退的实际 launch 参数和设备编译哈希与基线相同。Q17 和混合短 Q 的中位数分别为 0.4977 / 0.5039 ms 和 0.5586 / 0.5628 ms（基线 / 窄守卫），二者的逐轮耗时范围均有重叠。在 Q=KV=2,048 时为 34.8877 / 31.5308 ms，候选编译哈希与宽守卫相同。窄守卫未重新运行 KV=8K/32K 的单卡计时，上表两项取自宽守卫实验。下节使用相同 compiled 模式实测四卡端到端性能和生成质量。[窄守卫的实际 launch、哈希和计时](../raw/attention-prefill/micro-blockm32-q2048/verification.json) · [服务 A/B 入口](../../kernels/attention_prefill/run_serving_compare.sh)

## 四卡 compiled 服务的启动记录

首次启动兼容基线时，四个 TP worker 均报告实际 graph pool 用量，并留下加载模块与 60 层 Attention 的记录。rank 0 明确记录图捕获完成，随后在服务健康就绪前退出。EngineCore 在 07:59:27 UTC 记录 `Worker proc VllmWorker-0 died unexpectedly (exit code: None)`。其后出现的连接重置和 `RuntimeError: cancelled` 属于这次退出后的日志。事后可见 cgroup 的 `oom`、`oom_kill` 均为 0，原轮缺少同步的前后计数和原生崩溃栈，具体原因仍未定位。08:00:03 UTC 已释放端口与四卡，整轮没有性能或质量请求。[40 份现场原件与 SHA-256](../raw/attention-prefill/serving-compiled-initial-failure/artifact-manifest.json) · [错误顺序、行号与观察范围](../raw/attention-prefill/serving-compiled-initial-failure/failure-index.json)

在相同的模型、卡组、compiled 和图捕获参数下重启基线，仅增加 `PYTHONFAULTHANDLER=1` 及启动阶段的只读进程观察。08:05:34 UTC 已确认健康就绪，随后开始无 profiler 的配对服务实验。两臂分别完成全部性能、质量请求并回收后，实验状态为 0。前文 86.11%–88.04% 的设备活跃时间占比只来自此前单条 eager 采样，不能用来分解这次 compiled 客户端请求的时延。

启动时的编译缓存状态有差异：首次失败的基线为 `(1, 2048)` 范围编译了 34.05 秒，并写入 AOT 缓存；成功重试的基线与候选均从相同缓存路径加载该范围，分别用时 2.981、3.015 秒。三个进程仍各自完成设备图捕获，rank 0 记录用时分别为 10、2、2 秒。这些日志说明重试复用了编译缓存，尚不能解释第一次退出，也不能据此归因正式请求的性能变化。[首次编译日志](../raw/attention-prefill/serving-compiled-initial-failure/baseline/server/stdout.log) · [成功基线日志](../raw/attention-prefill/serving-compiled/baseline/server/stdout.log) · [成功候选日志](../raw/attention-prefill/serving-compiled/blockm32_q2048/server/stdout.log)

## 四卡 compiled 服务的配对结果

两臂均为 Gemma 4 31B-it BF16、TP4、并发 1、每步预算 2,048 token、开启分块 Prefill。编译模式都是 `VLLM_COMPILE`，图策略是 `FULL_AND_PIECEWISE`，capture sizes 为 1、2、4。两次启动均由四个独立 worker 登记实际加载的模块与 60 层，日志中每个 rank 都有图池实测值，rank 0 均明确记录图捕获完成。仅候选使用窄守卫源码。性能阶段未开启 profiler，因此这里能核对服务配置、加载源码和请求结果，单个已计时请求实际命中哪次设备 kernel 尚无逐调用 trace。[运行参数与源码哈希对照](../raw/attention-prefill/serving-compiled/runtime-pair.json) · [两臂图捕获日志行和 worker](../raw/attention-prefill/serving-compiled/independent-replay.json)

每种输入长度先热身一次，再独立测三次。表中每一项依次为基线 / 窄守卫的三个正式请求中位数，百分比为“候选中位数 ÷ 基线中位数 − 1”。TPOT 取首末生成 token 的接收时间差除以 127。

| 输入 / 输出 | TTFT 秒 | TTFT 变化 | 完整请求秒 | 完整请求变化 | TPOT 毫秒 | 输出 token/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 / 128 | 11.497 / 10.755 | −6.45% | 19.699 / 18.968 | −3.71% | 64.591 / 64.665 | 6.498 / 6.748 |
| 32,768 / 128 | 109.978 / 97.147 | −11.67% | 126.194 / 113.396 | −10.14% | 127.760 / 127.926 | 1.014 / 1.129 |

三次配对均观察到首 token 更早到达。按相同输入与轮次逐对相减，8K 的 TTFT 差依次为 −745.93、−743.58、−741.59 毫秒，32K 为 −12,831.03、−12,808.54、−12,811.09 毫秒。先算每对差再取中位数分别为 −743.58、−12,811.09 毫秒，与直接相减两臂中位数的 −741.59、−12,831.03 毫秒口径不同。两组 TPOT 都略增，这组请求观察到的时间收益集中在首 token 之前。基线整臂先跑、候选整臂后跑，每格三次；该次对照尚未消除运行先后和时间变化的影响。[三轮逐对时延和中位数](../raw/attention-prefill/serving-compiled/independent-replay.json)

16 条性能请求均用不同的 cache salt，两臂八对原始输入逐 token 相同，服务逐条回显了完整输入 ID。正式请求每臂本地计算 122,880 个提示 token，计入热身后为 163,840。每条请求的本地缓存命中和外部 KV 均为 0。八对输出均为 128 个 token，所有 ID、文本和 length 停止原因相同。独立复算将响应 SSE 与逐行到达时间逐一对齐，以每个生成 token 单独到达的时间戳复原了逐请求的 TTFT 与 TPOT。墙钟终点另取于收到 `[DONE]` 之后，16 次与实际 `[DONE]` 抵达时刻的最大差为 0.00554 毫秒。[原始请求与 SSE](../raw/attention-prefill/serving-compiled/baseline/perf/) · [候选原始记录](../raw/attention-prefill/serving-compiled/blockm32_q2048/perf/) · [独立复算代码](../raw/attention-prefill/serving-compiled/independent_replay.py)

独立的八题质量评测中，两臂均答对 7/8，同错 `follow`。八对自由生成的输出 ID 全部一致，220 个固定参考答案 token 的对数概率逐位相同，平均负对数似然均为 **0.065164 nats/token**。短题输入为 28、50 个 token，其余六题为 2,781–2,858 个 token。较长题可能包含完整的 2,048-token 分块，实际调度与逐 token 内核分派未在这些请求上采样。[分题答案、长度与 NLL](../raw/attention-prefill/serving-compiled/quality-compare.json) · [固定题原始输出](../raw/attention-prefill/serving-compiled/blockm32_q2048/quality/)

基线与候选分别于 08:16:23、08:28:27 UTC 确认端口和四卡释放。成功运行的 193 份现场原件包括两个仅在各自服务启动期运行的观察器及记录。旧失败原件独立保留。[原始文件映射与 SHA-256](../raw/attention-prefill/serving-compiled/artifact-manifest.json) · [基线回收](../raw/attention-prefill/serving-compiled/baseline/release.json) · [候选回收](../raw/attention-prefill/serving-compiled/blockm32_q2048/release.json)

## 第二轮单卡实验，改变 PV 的累加顺序

这一轮用已完成服务对照的窄守卫 `blockm32_q2048` 作控制，两臂均保持 M32、Q4、KV tile 16 和单流水级。控制组先从零计算这一块注意力权重与 V 的乘积，再合并上一块的输出。候选 `pvacc_q2048` 把按当前 softmax 比例重标定的旧 FP32 输出直接交给矩阵乘作为累加初值。实测编译产物的 TTGIR 与此相符，LLVM IR 中 64 处静态 MMA 调用里，从零开始的由 33 处变为 1 处。每线程静态私有内存由 1,164 降至 1,072 字节。这是编译资源读数，尚未采集运行中的 spill 次数和内存流量，无法将全部耗时差归因于这 92 字节。[实际 IR、LLVM 与 ELF 记录](../raw/attention-prefill/micro-pvacc-q2048/dataflow.json)

固定 Q 长 2,048，KV 长 2K、8K、32K 时，控制 / 候选的单卡 stream event 中位耗时分别为 **31.461 / 19.878、198.693 / 124.968、870.739 / 549.119 毫秒**，对应 1.583×、1.590×、1.586×。9 个冒烟用例及 3 个长形状通过预设 FP32 参考标准（绝对容差 0.025、相对容差 0.03、相对 L2 上限 0.02）。改变累加顺序会改变舍入。32K 的 8,388,608 个 BF16 输出中有 39,894 个与控制组不同，最大绝对差 0.00048828125；两臂相对 FP32 的 L2 误差为 0.002238746 和 0.002238767。七个回退用例逐元素相同。[逐轮计时与误差](../raw/attention-prefill/micro-pvacc-q2048/long.json) · [运行命令与数值验收](../raw/attention-prefill/micro-pvacc-q2048/README.md)

## 第二轮四卡服务，PV 提速伴随长文质量变化

**维持窄 M32 作为服务基线，PV 保留为实验候选。** 在相同输入上，PV 把 32K 的首 token 中位时间从 97.164 秒降至 70.775 秒。四篇自然文本的 1,024 个固定参考位置上，PV 给真实后续 token 的平均负对数似然由 7.191674 增至 7.282900 nats/token，四篇的贪心续写均出现分叉。[独立性能复算](../raw/attention-prefill/serving-pvacc-q2048/independent-replay.json) · [长文逐位置得分](../raw/attention-prefill/serving-pvacc-q2048/long-quality-scalar-comparison.json)

本轮先运行 PV，再重新启动窄 M32，均为同一台四卡 C500、31B TP4、compiled 模式、2,048-token Prefill 分块、并发 1。两臂四个 worker 均记录了预期的模块 SHA，均完成 mixed PIECEWISE 和 decode FULL 图捕获。每种长度用同一批固定输入，生成 128 个 token，各预热一次，再测三次。下表降幅按两臂**各自三次耗时的中位数之比**计算；另一个统计量是每对差值的中位数，8K 和 32K 的 TTFT 分别缩短 1.665 和 26.400 秒。运行顺序固定，时间和顺序效应尚未拆开。[实际启动与运行配置](../raw/attention-prefill/serving-pvacc-q2048/runtime-pair.json) · [逐轮结果](../raw/attention-prefill/serving-pvacc-q2048/performance-compare.json)

| 输入 / 生成 | 窄 M32 TTFT | PV TTFT | 降幅 | 窄 M32 墙钟 | PV 墙钟 | 降幅 | 窄 M32 → PV TPOT |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8K / 128 | 10.750 s | 9.073 s | 15.60% | 18.952 s | 17.299 s | 8.72% | 64.665 → 64.781 ms |
| 32K / 128 | 97.164 s | 70.775 s | 27.16% | 113.404 s | 87.004 s | 23.28% | 127.789 → 127.770 ms |

SSE 中每个生成 token 单独到达，16 条请求的墙钟终点与实际 `[DONE]` 到达最多相隔 0.0084 毫秒。每臂累计 163,840 个输入 token 由本地计算，逐请求前缀命中和外部 KV 均为 0。两组预热的输出 ID 相同，六组正式配对中有两组相同、四组分叉。因此完整请求耗时也包含各自实际生成序列的解码；TTFT 的比较使用相同提示。两臂分别在 09:00:39 和 09:13:12 UTC 完成回收。[计时、逐行 SSE 与可执行复算](../raw/attention-prefill/serving-pvacc-q2048/README.md) · [PV 回收](../raw/attention-prefill/serving-pvacc-q2048/pvacc_q2048/release.json) · [窄 M32 回收](../raw/attention-prefill/serving-pvacc-q2048/baseline/release.json)

固定八题均答对 7/8，两臂同错 `follow`，八个自由生成答案的 token ID 均一致。220 个参考答案位置中有 187 个对数概率完全一致，平均 NLL 从 0.065164 升至 0.069820 nats/token。[八题答案与参考概率](../raw/attention-prefill/serving-pvacc-q2048/quality-compare.json)

另将本轮窄 M32 与上一轮独立启动的同源码服务交叉核对：八次性能请求的输入和全部 1,024 个生成 token 相同，八题自由答案和 220 个参考概率也逐项相同。这支持这些已复跑任务的可重复性；四篇自然长文尚未做同实现重复测量，不能据此估计其运行间波动。[从历史 SSE 与私有 HTTP 独立复核的摘要](../raw/attention-prefill/serving-pvacc-q2048/independent-quality/summary.json)

长文实验固定四篇 WikiText-2 文章，各取 4,096 个输入 token。每个 2,048-token 分块的最后 128 个位置用相同正确续文打分，每篇合计 256 个位置。两块的平均 NLL 增量分别为 +0.082605 与 +0.099846 nats/token；四篇分别计算的平均增量也均为正。1,024 个位置的平均绝对差为 **0.351502**，P99 为 3.187620，最大为 **9.643860**。四段 64-token 贪心续写分别在从零计数的第 46、9、1、47 个位置首次分叉。这些数据覆盖指定四篇及相应窗口；固定问答得分相同不足以据此将候选提升为默认配置。[固定语料、窗口与重建命令](../raw/attention-prefill/serving-pvacc-q2048/README.md) · [逐篇与逐块统计](../raw/attention-prefill/serving-pvacc-q2048/long-quality-scalar-comparison.json)

观察器只在每条长文质量请求前后启停。四篇合计，PV 的四个 rank 在 320 次全局注意力目标 launch 上均记录 PV 开关启用，1,600 次窗口注意力 launch 均关闭；控制组的 320 次目标 launch 中没有该参数。每篇、每卡、每块均覆盖十个不同的全局层。此处的 CPU 侧 launch 记录验证了测分位置所在分块走到目标分支。性能请求的 TTFT、TPOT 和墙钟来自客户端，未采集同步设备 trace。重放全部私有历史 HTTP 和计数器后得到与现场逐字节相同的原始长文比较，公开文件可重算逐位置 NLL 的统计量。[逐请求观察回执及原件 SHA](../raw/attention-prefill/serving-pvacc-q2048/artifact-manifest.json) · [公开标量复算](../raw/attention-prefill/serving-pvacc-q2048/check_wikitext_scalars.py)

依据真实服务的 compiled hash 回查 AOT 缓存，H512 的 PV 累加初值与机器码确实不同；H256 窗口分支的 73,656 字节机器码则在两臂完全一致。固定八题中的两道短题所有参考概率相同，33 处差异全部来自输入超过 2,048 token 的题目。相同窗口机器码仍可接收不同的上游隐藏状态，这份证据不等于所有层输出相同。[实际服务 IR、可执行段与逐题复核](../raw/attention-prefill/runtime-analysis/README.md)

## 第三轮单卡实验，保持算式并增加 warp 数

`warps8_q2048` 从窄 M32 派生，只在原目标条件下指定 8 warps，保留原有 PV 乘加表达式、M32/Q4/KV tile16 和 stage1。38 个 CPU 分派用例确认只有七个目标调用新增这一参数，其他参数、网格和张量身份不变。实机的八个冒烟、三个长形状全部通过完整 FP32 参考检查，且两臂所有 BF16 的 16 位表示相同，包括正负零。每个长形状均检查 8,388,608 个输出元素。

| KV token | 窄 M32 事件 ms | 8 warps 事件 ms | 降幅 | 窄 M32 / 8 warps 设备核 ms |
|---:|---:|---:|---:|---:|
| 2,048 | 31.498 | 27.590 | 12.41% | 31.271 / 27.686 |
| 8,192 | 198.781 | 172.203 | 13.37% | 198.748 / 172.174 |
| 32,768 | 870.756 | 753.497 | 13.47% | 872.144 / 753.180 |

事件列仍采用八轮均衡 AB/BA、每轮三次调用的中位数；设备核列来自另一次 Kineto 采样。上述为单卡算子收益，以下另列四卡整条请求的收益与自然文本质量。[命令、完整输出检查及逐轮测量](../raw/attention-prefill/micro-warps8-q2048/README.md)

微基准实际编译产物中，去除源位置后，TTGIR 仅有 warp 布局和数量的变化，原 PV 从零累加后接 FMA 的顺序保留。每块线程从 256 增至 512；每线程静态私有存储从 1,164 降至 1,108 字节，动态共享内存仍为 65,536 字节。LLVM 的循环体向量全局读调用点由 8 减至 4，与更多线程分担读写相符；静态调用点减少不能直接换算为 HBM 流量、动态溢出或占用率的变化。[微核指令与资源复核](../raw/attention-prefill/warps8-codegen/README.md)

## 第三轮四卡验证，8 warps 作为下一轮对照

使用提交 `fbbef646e6608ba7a9001d0dcd2ca15fea2d2c07`，先 8 warps，后新启动的窄 M32。两臂均为同一模型、BF16 TP4、compiled、单并发、2,048-token Prefill 分块；8K/32K 各热身一次、正式三次，每条生成 128 token。表中降幅按两臂各自三次中位数之比计算。两臂分块运行，时间与运行顺序效应尚未拆开。[实际命令与配置](../raw/attention-prefill/serving-warps8-q2048/README.md) · [逐轮原始比较](../raw/attention-prefill/serving-warps8-q2048/performance-compare.json)

| 输入 / 生成 | 窄 M32 TTFT | 8 warps TTFT | 降幅 | 窄 M32 墙钟 | 8 warps 墙钟 | 降幅 | 窄 M32 → 8 warps TPOT |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8K / 128 | 10.745 s | 10.439 s | 2.85% | 18.995 s | 18.644 s | 1.84% | 64.955 → 64.586 ms |
| 32K / 128 | 97.147 s | 92.516 s | 4.77% | 113.363 s | 108.739 s | 4.08% | 127.679 → 127.711 ms |

包括预热在内的八对性能请求，生成的 1,024 个 token ID 和文本全部相同。固定八题仍同为 7/8，八个自由答案相同，220 个参考概率逐项相同，平均 NLL 均为 0.0651637456。四篇相同的 4,096-token 自然文本上，1,024 个参考位置的 NLL 差全部为零，两臂平均均为 7.1916743326；四段各 64-token 续写也完全相同。这些验收覆盖本次固定输入，尚未测量新候选的并发 4 吞吐或更广泛语料质量。[性能复算](../raw/attention-prefill/serving-warps8-q2048/independent-replay.json) · [固定问答](../raw/attention-prefill/serving-warps8-q2048/quality-compare.json) · [长文标量](../raw/attention-prefill/serving-warps8-q2048/long-quality-scalar-comparison.json)

四卡长文回执确认每篇两个完整 Prefill 块都包含十个全局层和五十个窗口层。全局层实际编译参数为控制 4 warps、候选 8 warps；两臂窗口层均为 4 warps。候选的 H512 服务编译散列为 `5f85404e…`，虽然与单卡微基准不同，xcore1000 目标 ELF 全部 54,792 字节一致。差异来自未参与计算的 `softcap` 形参签名。这些观测发生在性能测量结束后的质量请求，不能替代性能请求本身的设备时间归因。[服务编译产物与逐 rank 记录](../raw/attention-prefill/warps8-serving-codegen/README.md)

两臂分别于 10:00:17、10:12:50 UTC 正常回收，事后四卡进程表为空。后续在相同模型和调度范围内以 `warps8_q2048` 为优化起点，保留窄 M32 用于历史复现。微核的 13.47% 降幅与 32K 整条请求的 4.08% 分属不同测量范围；下一步优先重新采集当前 compiled 配置的设备时间，再判断窗口层与其他阶段的优化空间。
