# 31B 长提示的 Attention 设备时间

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

上述加速比对应单卡算子。PV 的整模型服务性能及长文本质量仍待验证。计划另用四篇各 4,096 token 的自然文本检查 1,024 个固定参考位置，并比较四段各 64 token 的贪心续写，记录测试位置所属的 Prefill 分块。
