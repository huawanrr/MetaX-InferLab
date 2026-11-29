# Gemma 4 31B TP4 的长 Prefill

基线取自当前 31B TP4 服务使用的 C500 兼容版。冻结官方 `triton_unified_attention.py` 的 SHA-256 为 `992a2bc892e2e2b43fbd3c8163816ccf7e97ced56cb542bd827adb0ddb2df9fa`。生成器先重建兼容版并核对 SHA-256，再另存单变量候选。两个模块都可以在独立进程中加载，厂商安装目录保持原样。[此前原版的启动错误](../../results/raw/attention/original.log) · [可运行基线的兼容改动](../../scripts/c500_triton_attention/prepare.py)

候选只在本次纯文本全局因果 Prefill 的参数下允许 tile 从 16 增至 32。每卡 8 个 query 头、1 个 KV 头、每头 512 维，输入、KV 与输出均为 BF16，未量化，实际 kernel 页长 32，softmax scale 为 1，`num_stages=1`。每个 batch 可能混入单 token 序列，故包括 1/33/17 的不等长混排。单 token batch 继续走基线。256 维、滑窗、量化、tensor descriptor、其它输出类型及视觉前缀等均保留兼容配置。

31B TP4 的 cache 配置基础块长为 16，混合 KV manager 为全局层分配每块 32 个 token、滑窗层 16。MACA 后端支持 16 的倍数。BF16 缓存形状为 `[blocks, kv_heads, block, 2*dim]`，取实际 backend stride order 后，执行与服务相同的 `transpose(1,2).split(dim, dim=-1)`。全局层的 KV 投影可以共享权重，测量中使用独立的归一化后 K 和 V。真实 worker 的 K/V 视图、每层实际块长、scale、选定分支和 kernel 计时以回调与设备 trace 为准。[缓存页统一](../../docs/03_kv_cache.md) · [TP4 cache 配置](../../results/raw/kv-cache/tp4-31b-cache.prom)

## 生成与单卡测量

以下命令从仓库根目录运行。使用新目录保留每次运行的两个模块、清单、完整命令、真实标准输出、标准错误及退出状态。

```bash
RUN=$(mktemp -d /data/MetaX-InferLab/runs/attention-prefill-XXXXXX)
run_logged() {
    local label=$1
    shift
    printf '%q ' "$@" > "$RUN/$label.command"
    printf '\n' >> "$RUN/$label.command"
    local status=0
    "$@" > "$RUN/$label.stdout" 2> "$RUN/$label.stderr" || status=$?
    printf '%s\n' "$status" > "$RUN/$label.status"
    return "$status"
}
run_logged prepare python -P kernels/attention_prefill/prepare.py --output "$RUN/modules" &&
run_logged check-cpu python -P kernels/attention_prefill/check_cpu.py --modules "$RUN/modules"

# 全局页长 32 应先经真实 TP4 worker 确认。以下工作负载需独占单卡。
run_logged smoke env CUDA_VISIBLE_DEVICES=0 python -P kernels/attention_prefill/benchmark.py \
    --modules "$RUN/modules" --global-kernel-block 32 --suite smoke --output "$RUN/smoke" &&
run_logged long env CUDA_VISIBLE_DEVICES=0 python -P kernels/attention_prefill/benchmark.py \
    --modules "$RUN/modules" --global-kernel-block 32 --suite long --output "$RUN/long"
```

长形状固定 Q=2048，KV 分别为 2048、8192、32768，后两组覆盖已缓存前缀。输入为合成张量；FP32 参考按 query 分块、遍历所有 query 位置和头。先检查完整输出和实际启动参数，预热后按八轮均衡 AB/BA 顺序用设备事件计时。独立的检查调用保存 Triton 编译器暴露的共享内存、寄存器和 spill 字段；缺少的值保持空值。另一次独立调用保存每个用例和实现的 Kineto 原始压缩 trace。若候选资源超限或未通过正确性，检查 `measurements.json` 的逐实现记录、traceback 和 stderr，再决定是否测试独立的下一项改动。

数值验收同时要求每个有限输出满足 `atol=0.025, rtol=0.03`，整张输出相对 FP32 参考的 L2 误差至多 2%。后一项用于检查 32K 前缀下幅值较小的分量。流计时重复访问同一份 KV，包含两次事件之间的实际 launch 间隔；独立 Kineto 文件提供逐 kernel 设备耗时。若所有用例的实际启动参数都未切换到 tile 32，报告标为 `not_applicable`，退出码为 3，提醒后续服务 A/B 暂无候选可比较。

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

从仓库根目录运行。四卡均空闲、候选已通过单卡正确性和资源检查后，脚本依次启动 31B BF16 TP4 基线与 tile32 候选。服务参数相同，包括模型长度 33,280、chunked Prefill 每步最多 2,048 token、开启前缀缓存。服务默认监听本机端口 18423，可通过 `C500_ATTN_SERVING_PORT` 指定空闲端口。[启动脚本](run_serving_compare.sh)

第二个参数选共同的执行模式。`eager` 是本轮长 PD 对照和设备归因使用的模式；`compiled` 使用原短请求基线的 `VLLM_COMPILE` 与 `FULL_AND_PIECEWISE` 策略，按当前最多四条序列捕获 1、2、4 的形状。选择写入 `execution-mode.txt`，两臂实际参数须完全相同。原短基线的上下文为 4096、捕获上限为 8，不能直接把旧数字当作新长输入的对照。候选收益应在共同启用编译和图的配置下重新验证。[历史 TP4 实际配置](../../results/raw/baselines/31b-tp4/stdout.excerpt.txt)

```bash
AB_PARENT=$(mktemp -d /data/MetaX-InferLab/runs/attention-serving-XXXXXX)
bash kernels/attention_prefill/run_serving_compare.sh "$AB_PARENT/ab" compiled > "$AB_PARENT/driver.log" 2>&1
# 如需与本轮 eager 部署对照，另取新目录并将第二个参数改为 eager。
```

每臂先后测 8,192 和 32,768 token 的输入。每个长度独立热身一次，再串行发三条请求，每条生成 128 token。两臂按输入长度和轮号配对，使用同样的输入 token ID、贪心采样和随机种子。每条请求使用唯一的 cache salt，并以该请求前后的 Prometheus 计数确认全部输入由本地计算。四个 worker 只在启动时登记内核源码指纹。计时服务不启用 profiler，客户端从发送请求计时到收到 SSE 的 `[DONE]`。TTFT 取首个含生成 token 的事件，只有每个事件都恰好交付一个 token 时才报告 TPOT。[测量与原始响应复核](serving_compare.py)

先看 `ab/performance-compare.json` 的六对正式结果，再到各臂的 `perf/i8192-r1/` 等目录查看实际请求、完整 SSE、生成文本、整数 token ID 和前后缓存指标。贪心生成中，一个位置的 token 变化会改变后续解码的输入。对照文件给出首个分叉位置和两条序列的相同位置数。长度和缓存计数通过的配对仍可比较耗时，分叉后的解码沿各自的前缀进行。两臂分块运行，先基线、后候选，三轮中位数仍包含运行顺序的影响。出现值得复查的收益时，可再安排一轮反序对照。

每臂完成性能请求后，另跑相同的八道固定问答，保存生成文本、token ID、按标准答案的判分，以及 teacher forcing 给出的标准答案逐 token 对数概率。`ab/quality-compare.json` 汇总答对题数、生成序列一致题数和可取得的配对 NLL。这八题用于检查已测任务的行为变化。每臂停止后，`release.json` 记录端口与四卡进程表的逐次检查。停止和等待共用 35 秒期限，任一资源仍被占用时结束本次运行并保留现场。[固定问答与评分](../../benchmarks/kv_cache/quality.py) · [回收检查](serving_release.py)
