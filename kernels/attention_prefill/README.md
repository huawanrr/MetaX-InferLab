# Gemma 4 31B TP4 的长 Prefill

基线取自当前 31B TP4 服务使用的 C500 兼容版。冻结官方 `triton_unified_attention.py` 的 SHA-256 为 `992a2bc892e2e2b43fbd3c8163816ccf7e97ced56cb542bd827adb0ddb2df9fa`。生成器先重建兼容版并核对 SHA-256，再另存单变量候选。两个模块都可以在独立进程中加载，厂商安装目录保持原样。[此前原版的启动错误](../../results/raw/attention/original.log) · [可运行基线的兼容改动](../../scripts/c500_triton_attention/prepare.py)

前三项候选分别从同一兼容版派生，触发条件为纯文本全局因果 Prefill。每卡 8 个 query 头、1 个 KV 头、每头 512 维，输入、KV 与输出均为 BF16，未量化，实际 kernel 页长 32，softmax scale 为 1，`num_stages=1`。每个 batch 可能混入单 token 序列，故包括 1/33/17 的不等长混排。单 token batch 继续走基线。256 维、滑窗、量化、tensor descriptor、其它输出类型及视觉前缀等均保留兼容配置。

`tile32` 将一次读取的 KV token 从 16 增至 32。首个冒烟用例 Q=17、KV=257 在 C500 上报告需要 81,920 字节共享内存，设备上限为 65,536；同输入的基线使用 49,152 字节，通过 FP32 参考检查。该候选在第一次 launch 前退出，未取得设备耗时。此前独立进程缺少 KV 布局时还触发了 vLLM 配置断言，两次运行的原始命令、标准错误和冻结源码均已归档。[错误及资源记录](../../results/raw/attention-prefill/micro-tile32/tile32.json) · [运行原件](../../results/raw/attention-prefill/micro-tile32/attempts.tar.gz)

首次分发把启动与上传放在同一个远端任务中，启动先执行，Bash 返回 `No such file or directory`。归档的 `initial-dispatch/driver.log` 保留了原错，该次未取得进程退出码。随后等上传结束、确认脚本存在，再单独启动。第一次实际运行因缺少当前 vLLM 配置退出；下一次在新目录显式指定实测的 NHD 布局，进入了内核资源检查。[首次实际运行的异常栈](../../results/raw/attention-prefill/micro-tile32/config-missing.json)

`blockm32` 保留 KV tile16，每个程序处理的 query/head 行从 16 增至 32。因为 8 个 query 头共享一个 KV 头，`BLOCK_Q` 从 2 变为 4。wrapper 使用新的 `BLOCK_Q` 推导实际 grid，候选在同一批 KV 上处理更多 query 行。两臂保留原有 warps 和 stages；编译资源、完整数值和实测耗时分别验收。

`blockm32_q2048` 让同一内核选择仅在批次内最长 query **恰好有 2,048 个 token** 时生效，对应当前服务一次可调度的最大 token 数。短尾块、解码、整批不足 2,048 的请求保留基线。两条各 1,024 token 的序列合计虽有 2,048，最长 query 仍为 1,024，也会回退。独立 CPU 检查执行了三份实际 Python wrapper，对照了 38 组输入的 launch 参数、grid 和张量对象。

第四项 `pvacc_q2048` 以已验证的 `blockm32_q2048` 为对照。两臂的目标形状都使用 M32、Q4、KV tile16；候选将已乘过 alpha 的 FP32 累加器作为 `tl.dot(P.to(V.dtype), V, acc=acc)` 的初值。与窄版的差别仅在已命中的 Q2048 运算顺序。生成清单里的 `baseline_variant` 标出本轮对照；启动前从固定 SHA 的官方源码重建两臂，并复核与已审草案的指纹。[真实编译数据与舍入反例](../../results/raw/attention-prefill/pv-acc-analysis/README.md)

PV 已完成四卡服务对照：32K TTFT 中位数降低 27.16%，但四篇自然长文的平均 NLL 上升且生成均有分叉。PV 保留为实验候选，随后继续从窄 M32 优化。[服务性能与质量复核](../../results/reports/attention-prefill.md#第二轮四卡服务pv-提速伴随长文质量变化)

第五项 `warps8_q2048` 也从窄 M32 派生，仅在相同目标条件下显式指定 `num_warps=8`。GPU kernel 与辅助函数源码保持相同，累加算式、分块和网格均不变。CPU 检查执行 38 组真实 wrapper 调用，核对七个目标只新增该 launch 参数，31 个回退保留全部参数与张量身份。实际编译布局仍可能改变，因此单卡测量另设严格门槛：完整有限 BF16 输出的 16 位表示须与控制组逐元素相同，包括正负零。未通过则保存错误和差异数量，停止后续长形状。本候选通过单卡门槛后，使用同一套服务入口复测请求延迟与长文质量。[完整 wrapper 检查](check_warps.py)

8-warps 已通过 11 个单卡用例及四卡 compiled 服务验证。相对新启动的窄 M32，32K 首 token 和整条请求耗时分别降低 4.77%、4.08%，8K 分别降低 2.85%、1.84%；所有配对生成结果和本轮参考概率相同。后续同范围优化以该版本为起点，旧比较的对照来源仍由冻结清单保留。[正式配对结果与未测范围](../../results/reports/attention-prefill.md#第三轮四卡验证8-warps-作为下一轮对照)

31B TP4 的 cache 配置基础块长为 16，混合 KV manager 为全局层分配每块 32 个 token、滑窗层 16。MACA 后端支持 16 的倍数。BF16 缓存形状为 `[blocks, kv_heads, block, 2*dim]`，取实际 backend stride order 后，执行与服务相同的 `transpose(1,2).split(dim, dim=-1)`。全局层的 KV 投影可以共享权重，测量中使用独立的归一化后 K 和 V。真实 worker 的 K/V 视图、每层实际块长、scale、选定分支和 kernel 计时以回调与设备 trace 为准。[缓存页统一](../../docs/03_kv_cache.md) · [TP4 cache 配置](../../results/raw/kv-cache/tp4-31b-cache.prom)

## 生成与单卡测量

等真实 TP4 worker 确认全局层物理页长、选定的 C500 空闲后，从仓库根目录运行。第二个参数为全局 kernel 页长，本次实测 32。真实 TP4 的全局 K/V stride 为 `[32768,1024,1024,1]`，V 的元素偏移为 512。窗口层四个 KV 头的 stride 为 `[32768,2048,512,1]`，V 偏移为 256，确认 NHD 排列。独立进程通过 `VLLM_KV_CACHE_LAYOUT=NHD` 复现这两组视图。脚本设置非交互 shell 所需的 MACA 编译器和库路径，并在新目录中冻结和校验源码。

```bash
PARENT=$(mktemp -d /data/MetaX-InferLab/runs/attention-prefill-XXXXXX)
CUDA_VISIBLE_DEVICES=0 bash kernels/attention_prefill/run_benchmark.sh "$PARENT/run" 32
# 复现第二项时另取新输出目录。
CUDA_VISIBLE_DEVICES=0 bash kernels/attention_prefill/run_benchmark.sh "$PARENT/blockm-run" 32 blockm32
# 测量短输入回退以及完整 Q=2048 块命中。
CUDA_VISIBLE_DEVICES=0 bash kernels/attention_prefill/run_benchmark.sh "$PARENT/exactq-run" 32 blockm32_q2048 smoke
# PV 累加专用对照，smoke 通过后测固定 Q=2048 的三个 KV 长度。
CUDA_VISIBLE_DEVICES=0 bash kernels/attention_prefill/run_benchmark.sh "$PARENT/pv-run" 32 pvacc_q2048 smoke-long
# 保留 M32 算式，只调整目标调用的 warp 数；失败即停。
CUDA_VISIBLE_DEVICES=0 bash kernels/attention_prefill/run_benchmark.sh "$PARENT/warps8-run" 32 warps8_q2048 smoke-long
```

`run/steps/` 保存每步的实际命令、起止 UTC、stdout、stderr 和退出码。先生成模块、校验 CPU 参考与分支，再检查所选卡的进程与显存。smoke 通过且所选卡仍空闲才进入 long。根目录的 `status` 保存整次运行的退出码。每个 suite 的 `measurements.json`、设备 trace 与编译资源可独立复核。[单卡启动脚本](run_benchmark.sh)

长形状固定 Q=2048，KV 分别为 2048、8192、32768，后两组覆盖已缓存前缀。输入为合成张量；FP32 参考按 query 分块、遍历所有 query 位置和头。先检查完整输出和实际启动参数，预热后按八轮均衡 AB/BA 顺序用设备事件计时。独立的检查调用保存 Triton 编译器暴露的共享内存、寄存器和 spill 字段；缺少的值保持空值。另一次独立调用保存每个用例和实现的 Kineto 原始压缩 trace。若候选资源超限或未通过正确性，检查 `measurements.json` 的逐实现记录、traceback 和 stderr，再决定是否测试独立的下一项改动。

数值验收同时要求每个有限输出满足 `atol=0.025, rtol=0.03`，整张输出相对 FP32 参考的 L2 误差至多 2%。后一项用于检查 32K 前缀下幅值较小的分量。流计时重复访问同一份 KV，包含两次事件之间的实际 launch 间隔；独立 Kineto 文件提供逐 kernel 设备耗时。若所有用例的实际启动参数均沿用基线，报告标为 `not_applicable`，退出码为 3。

PV 比较逐项核对实际 launch 的参数、张量角色、grid、warps 和 stages，记录逐臂的 FP32 绝对误差分位数（P50/P95/P99/P99.9）、最大差、相对 L2 及两臂 BF16 不同元素数。未触发的分支要求输出逐元素相同。其 9 个冒烟用例包含一个有符号 V 相消的输入，序列中有相同的 tile 最大值和一次明显的最大值跃升。该用例用独立 FP32 前缀和计算参考值，CPU 首先在 9 个边界位置用 FP64 显式 softmax 复核。三组长形状使用原有随机输入和完整 FP32 oracle。

### C500 单卡实测

blockm32 通过 7 个 smoke 和 3 个长形状。5 个用例实际切换参数，另外 5 个回退。10 组输入的两臂 BF16 输出逐元素一致，均通过 CPU FP32 检查。候选使用 65,536 字节共享内存，每个程序保留 4 个 warps。表中列出 Q=2048、单请求的同一层调用，事件列为八轮中位数，Kineto 列为独立采集的一次设备 kernel 耗时。[逐用例原始 JSON](../../results/raw/attention-prefill/micro-blockm32/long.json) · [完整命令、冻结源及设备 trace](../../results/raw/attention-prefill/micro-blockm32/attempt.tar.gz)

| KV token | 基线事件 ms | blockm32 事件 ms | 基线 / 候选 | 基线 / 候选 Kineto ms |
|---:|---:|---:|---:|---:|
| 2,048 | 34.88 | 31.42 | 1.110× | 34.76 / 31.53 |
| 8,192 | 233.50 | 198.47 | 1.177× | 233.77 / 197.92 |
| 32,768 | 1,030.26 | 870.40 | 1.184× | 1,028.96 / 868.73 |

短 Prefill 的结果方向相反。Q=17、KV=257 的事件中位数从 502.83 增至 769.45 µs，Q 长度 1/33/17 的混排从 557.53 增至 775.17 µs。两例独立设备核耗时也随之上升。当前分支覆盖这些短输入，实际请求耗时取决于调度器切出的 query 长度和各层所占时间。[短形状、触发分支与逐轮计时](../../results/raw/attention-prefill/micro-blockm32/smoke.json) · [全部结果复核](../../results/raw/attention-prefill/micro-blockm32/verification.json)

`blockm32_q2048` 在同卡通过 8/8 项。前述短尾、混排及其他五个回退用例的 kernel hash、网格和启动参数均与基线一致。短尾事件中位数为 497.71 / 503.89 µs，混排为 558.59 / 562.77 µs（基线 / 候选）。Q=2048、KV=2048 触发 `BLOCK_M=32`，事件从 34.89 降至 31.53 ms，独立设备核从 34.95 降至 31.37 ms。八组两臂输出逐元素相同。窄版只重测这一个长形状，其实际编译指纹与上一轮同形状完全一致；其余两个长形状的设备耗时见上方宽版实测。窄版源码 SHA-256 为 `5890064c5a1c425598c9ff813cb18cc5a5d17579bb27e87076cc5c4fcc6070cf`。[窄版独立测量](../../results/raw/attention-prefill/micro-blockm32-q2048/smoke.json) · [编译指纹与计时复核](../../results/raw/attention-prefill/micro-blockm32-q2048/verification.json) · [本次命令、源码和 trace](../../results/raw/attention-prefill/micro-blockm32-q2048/attempt.tar.gz)

在相同的窄版 M32 基线上，`pvacc_q2048` 通过 9 个冒烟和 3 个长形状。Q=2048 时，2K、8K、32K 的单层事件耗时分别加速 1.583×、1.590×、1.586×。32K 的八轮中位数从 870.739 降至 549.119 ms；两臂有 39,894 / 8,388,608 个 BF16 输出不同，相对 CPU FP32 的 L2 误差分别为 0.002238746 和 0.002238767。实测编译产物确认 PV 的 MMA 使用重标定后的初值，每线程静态私有内存从 1,164 降至 1,072 字节。[PV 数据、误差和复现命令](../../results/raw/attention-prefill/micro-pvacc-q2048/README.md)

## 给真实请求排查耗时

只在独立 TP4 采样服务的 `C500_PYTHON_DEPS` 中加入本目录，设置 `INFERLAB_ATTN_PROFILE_DIR="$RUN/attention-calls"`，启动时指定 `--worker-cls profile_worker.PrefillProfileWorker` 和 torch profiler 的输出目录。保持当前运行参数，包括模型长度 33,280、每步 2,048 token、TP4 和 eager。服务就绪并完成预热后，打开 `/start_profile`，发送一个固定 8192:2 请求，再调用 `/stop_profile`。每个 rank 的安装清单和逐调用记录带有源码 SHA、层名、Q/K/V 视图和 host 标记。回调仅访问 tensor 元数据，整次请求的性能对照使用单独启动的无观察器服务。

```bash
PROFILE_ROOT=$(mktemp -d /data/MetaX-InferLab/runs/attention-profile-XXXXXX)
bash kernels/attention_prefill/run_profile.sh "$PROFILE_ROOT/profile" > "$PROFILE_ROOT/driver.log" 2>&1

# 也可对已经采集的原始记录单独重建归因结果。
python -P kernels/attention_prefill/profile_report.py \
    --worker "$PROFILE_ROOT/profile/attention-calls" --trace "$PROFILE_ROOT/profile/trace" \
    --output "$PROFILE_ROOT/rechecked-attribution.json"
```

归因器先在同一 host 线程内找到标记范围内的实际 launch，再以该 rank 的 correlation ID 关联设备 kernel。按形状汇总的微秒数是同卡设备时间区间的并集。若 trace 缺少 launch 关联，报告保留覆盖数并失败退出，方便排查。不同设备的累计时间不宜相加换算成请求延迟。正式服务 A/B 另用与 TP4 基线相同的固定 token、独立 cache salt、并发和三轮重复，另外保留正确答案和生成 token 序列。

## 两次真实服务启动，逐轮比较同一条请求

从仓库根目录运行。四卡均空闲、指定候选已通过单卡正确性和资源检查后，脚本启动 31B BF16 TP4 基线与候选。服务第三个参数选择 `tile32`（默认）、`blockm32`、`blockm32_q2048`、`pvacc_q2048` 或 `warps8_q2048`。前三项以兼容 M16 为对照，后两项以已验证的窄 M32 为对照，实际角色写入模块清单和性能报告。服务参数相同，包括模型长度 33,280、chunked Prefill 每步最多 2,048 token、开启前缀缓存。服务默认监听本机端口 18423，可通过 `C500_ATTN_SERVING_PORT` 指定空闲端口。[启动脚本](run_serving_compare.sh)

第二个参数选共同的执行模式。`eager` 是本轮长 PD 对照和设备归因使用的模式；`compiled` 使用原短请求基线的 `VLLM_COMPILE` 与 `FULL_AND_PIECEWISE` 策略，按当前最多四条序列捕获 1、2、4 的形状。选择写入 `execution-mode.txt`，两臂实际参数须完全相同。原短基线的上下文为 4096、捕获上限为 8，不能直接把旧数字当作新长输入的对照。候选收益应在共同启用编译和图的配置下重新验证。[历史 TP4 实际配置](../../results/raw/baselines/31b-tp4/stdout.excerpt.txt)

```bash
AB_PARENT=$(mktemp -d /data/MetaX-InferLab/runs/attention-serving-XXXXXX)
bash kernels/attention_prefill/run_serving_compare.sh "$AB_PARENT/ab" compiled blockm32_q2048 > "$AB_PARENT/driver.log" 2>&1
# 如需与本轮 eager 部署对照，另取新目录并将第二个参数改为 eager。
```

每臂先后测 8,192 和 32,768 token 的输入。每个长度独立热身一次，再串行发三条请求，每条生成 128 token。两臂按输入长度和轮号配对，使用同样的输入 token ID、贪心采样和随机种子。每条请求使用唯一的 cache salt，并以该请求前后的 Prometheus 计数确认全部输入由本地计算。四个 worker 只在启动时登记内核源码指纹。计时服务不启用 profiler，客户端从发送请求计时到收到 SSE 的 `[DONE]`。TTFT 取首个含生成 token 的事件，只有每个事件都恰好交付一个 token 时才报告 TPOT。[测量与原始响应复核](serving_compare.py)

先看 `ab/performance-compare.json` 的六对正式结果，再到各臂的 `perf/i8192-r1/` 等目录查看实际请求、完整 SSE、生成文本、整数 token ID 和前后缓存指标。贪心生成中，一个位置的 token 变化会改变后续解码的输入。对照文件给出首个分叉位置和两条序列的相同位置数。长度和缓存计数通过的配对仍可比较耗时，分叉后的解码沿各自的前缀进行。两臂分块运行，第四个参数可选 `baseline-first`（默认）或 `candidate-first`，顺序另存 `arm-order.txt`。三轮中位数仍包含运行顺序的影响。

每臂完成性能请求后，另跑相同的八道固定问答，保存生成文本、token ID、按标准答案的判分，以及 teacher forcing 给出的标准答案逐 token 对数概率。`ab/quality-compare.json` 汇总答对题数、生成序列一致题数和可取得的配对 NLL。这八题用于检查已测任务的行为变化。每臂停止后，`release.json` 记录端口与四卡进程表的逐次检查。停止和等待共用 35 秒期限，任一资源仍被占用时结束本次运行并保留现场。[固定问答与评分](../../benchmarks/kv_cache/quality.py) · [回收检查](serving_release.py)

PV 改动会改变部分 BF16 输出，服务对照还要求四篇自然长文；8-warp 候选沿用相同质量检查。以下数据路径已在当前服务器核验；准备器检查固定 parquet 和 31B tokenizer 的 SHA，再按指定文章生成居中的 4,096-token 窗口。第五个参数是这份输入清单。

```bash
PV_PARENT=$(mktemp -d /data/MetaX-InferLab/runs/attention-pv-serving-XXXXXX)
python -P kernels/attention_prefill/long_quality.py prepare \
    --parquet /data/inferlab-wikitext2.IXChGu/test.parquet \
    --model-dir /data/models/gemma-4-31B-it --output "$PV_PARENT/long-samples.json"
PYTHONFAULTHANDLER=1 bash kernels/attention_prefill/run_serving_compare.sh \
    "$PV_PARENT/run" compiled pvacc_q2048 candidate-first "$PV_PARENT/long-samples.json" \
    > "$PV_PARENT/driver.log" 2>&1
# 8-warp 复测使用新输出目录；同一份经过散列核验的语料清单可以复用。
WARP_PARENT=$(mktemp -d /data/MetaX-InferLab/runs/attention-warps8-serving-XXXXXX)
PYTHONFAULTHANDLER=1 bash kernels/attention_prefill/run_serving_compare.sh \
    "$WARP_PARENT/run" compiled warps8_q2048 candidate-first "$PV_PARENT/long-samples.json" \
    > "$WARP_PARENT/driver.log" 2>&1
```

此模式只在本机监听的服务启用开发 RPC。计时前核对四个 worker 未挂质量观察器；所有性能与固定问答请求完成后，才在每篇长文前后分别挂载、撤下观察器。逐 rank 的层名、实际 Q/K 长度、终端 launch 参数和编译指纹用于核验两块完整 Prefill。每篇直接比较块内两个 128-token 区间的参考概率，共 1,024 个位置，并保留每篇 64-token 贪心续写。完整 HTTP 字节、独立盐、缓存计数和 RPC 记录可复算，`long-quality-compare.json` 报告逐位置和逐篇变化。这四篇的结果不能外推为全面质量保证。[长文输入及评分](long_quality.py) · [只在质量阶段挂载的观察器](quality_observer.py)
