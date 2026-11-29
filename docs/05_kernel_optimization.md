# Gemma 4 的两个算子在 C500 上花了多少时间

同一条请求先经过 RMSNorm，随后在 MoE 层把激活交给选中的专家。这两处的性能问题不同。归一化要读写整张激活矩阵，专家矩阵乘还要让足够多的矩阵块同时开工。在单张 C500 上，TileLang 把大批量 RMSNorm 从 167.44 µs 降到 92.92 µs。把它接回 26B-A4B 并逐 token 核对后，512 输入、8 输出的整条请求仍在约 0.54 秒。专家数量和行数整齐时，合并矩阵乘的下发则有明显收益。[算子原始记录](../results/raw/kernels-20261128) · [真实请求](../results/raw/kernels-20261128/gemma/request_ab.json)

31B 长输入的后续采样显示，Attention 占每卡设备 kernel 活跃时间的 86%–88%。将全局层的 Q 分块扩大后，已测长形状的单层耗时下降约 10%–16%，短形状却变慢；因此服务候选限定在最大 Q 长 2,048 的目标调用。随后两臂共同启用编译和 Graph，在单并发、128-token 输出下各测三轮：8K 输入的首 token 延迟从 11.497 降至 10.755 秒，32K 从 109.978 降至 97.147 秒；整条请求耗时分别下降 3.71%、10.14%。全部配对输出一致，八道质量题两臂均答对七题。该轮按基线、候选分块运行，多并发与运行顺序影响仍待独立验证。[Attention 设备采样、资源失败和整模型对照](../results/reports/attention-prefill.md)

## RMSNorm 的数据流与调度

实验采用 26B-A4B 文本层的隐藏宽度 2816 和 ε = 10⁻⁶。每一行先在 FP32 累加平方，再乘均方根倒数和逐通道权重，写回 BF16。8192 行共有 23,068,672 个元素，按每个输入读一次、每个输出写一次、权重读一次计，最少搬运 92,280,320 字节。用这个数除以时间得到有效带宽。缓存命中和内核内部的重复读取会影响实际 HBM 流量。[测试参数与容差](../kernels/benchmark.py) · [TileLang 实现](../kernels/rmsnorm/tilelang_rms.py)

| 实现 | 每 block 线程数 | 每次调用中位数 | 有效带宽 | 占同卡拷贝基准 |
| --- | ---: | ---: | ---: | ---: |
| 官方 mcoplib RMSNorm | 1024 | 167.44 µs | 551.14 GB/s | 44.8% |
| TileLang | 128 | 92.92 µs | 993.17 GB/s | 80.7% |
| TileLang | 256 | 105.47 µs | 874.93 GB/s | 71.1% |

三者均对照 CPU FP32 结果逐元素验收。每种方法预热 10 次，随机交错执行 15 轮，每轮在设备事件之间连续调用 20 次，表内是每次调用的轮中位数。另取 4 次设备 trace，官方、128、256 线程的 kernel 时长中位数分别为 166.27、90.75、103.55 µs。[15 轮测量](../results/raw/kernels-20261128/rms8192/measurement.json) · [官方设备事件](../results/raw/kernels-20261128/rms8192/mcoplib.trace.json)

128 与 256 线程两版只改每个 block 的线程数。编译器为 128 线程版生成成对 BF16 读取，并为每个线程分配 38 个 MT、20 个 ST 寄存器。256 线程版逐个读取，分别用 36 个 MT、16 个 ST 寄存器。两份资源报告的栈帧均为 0 字节。MCTracer 也记录了官方内核每线程 30 个寄存器、88 字节静态共享内存。设备 trace 的 occupancy 为移植版 profiler 给出的估计值；这里的指标不能直接换算成逐周期活跃 wave 数。[128 线程生成代码](../results/raw/kernels-20261128/compiler/rms_128.cu) · [256 线程生成代码](../results/raw/kernels-20261128/compiler/rms_256.cu) · [编译器报告](../results/raw/kernels-20261128/compiler/rms_128.resources.txt) · [MCTracer 原生事件摘录](../results/raw/kernels-20261128/native/rms_mctracer.json)

![单次 kernel 的寄存器、共享内存和 occupancy 估计](../results/figures/kernel_launch_resources.png)

同份生成代码用 `mxcc -device-bin --offload-arch=xcore1000` 独立编译。对其中嵌入的 LLVM bitcode 用同一后端生成汇编，再生成目标文件，两种线程数的机器码 `.text` 均与对应独立编译产物逐字节相同。128 线程版内核静态包含 33 条 `ldg_b32` 与 11 条 `stg_b32`，256 线程版对应 33 条 `ldg_u16` 与 11 条 `stg_b16`。这些是单个函数体的静态指令计数。TileLang JIT 缓存的整个目标文件 `.text` 哈希另存，可区分两套构建产物。[128 线程 ISA](../results/raw/kernels-20261128/compiler/rms_128.s) · [256 线程 ISA](../results/raw/kernels-20261128/compiler/rms_256.s) · [指令计数和机器码哈希](../results/raw/kernels-20261128/compiler/isa.json)

### HBM 和 stall 计数如何核查

MCPTI API 18 的 `mcptiProfilerInitialize` 在本机成功。无负载枚举返回 5 个事件域、106 个原始事件和 166 个派生指标。另在空闲卡独立执行三个 RMSNorm 版本。逐个事件创建 event group、启用全部 4 个域实例、重置计数器，运行一次内核、设备同步后立即读取，再销毁 group。依据该 SDK 声明的 PER_INSTANCE 模式，逐实例调用 `mcptiMetricGetValue`。每个指标的原始事件通过重放相同输入分别采集。下面给出 SDK 读数，以及用它估算性能时遇到的限制。[枚举结果](../results/raw/kernels-20261128/native/mcpti.json) · [原始事件、实例值与每一步 API 返回码](../results/raw/kernels-20261128/native/rms_counters.json) · [派生值与控制输入](../results/raw/kernels-20261128/native/evaluated.json)

| 输出 | 官方 | TileLang 128 | TileLang 256 |
| --- | ---: | ---: | ---: |
| `dram_read_bytes` 四实例合计 | 5,793,184 | 8,684,944 | 8,679,008 |
| `dram_write_bytes` 四实例合计 | 5,767,200 | 5,767,200 | 5,767,200 |
| 有效带宽 / 本卡拷贝带宽 | 44.8% | 80.7% | 71.1% |
| 有效带宽 / HBM 理论带宽 | 29.9% | 53.9% | 47.5% |

本卡驱动 `mcDeviceGetAttribute` 返回 HBM 峰值时钟 1,800,000 kHz、总线宽 4,096 bit、L2 容量 8 MiB。HBM2e 每周期两次传输，理论带宽为 1.8 GHz × 2 × 4,096 / 8 = 1.8432 TB/s。这里的有效带宽按一次输入、权重读取和一次输出写回共 92,280,320 字节计算，方便对照同卡拷贝上限和理论上限。[驱动实测属性](../results/raw/kernels-20261128/native/mcpti.json) · [产品方披露的 HBM2e 类型](https://static.sse.com.cn/stock/disclosure/announcement/c/202506/002078_20250630_46TM.pdf)

每个 RMSNorm 输出张量独占 46,137,344 字节，SDK 返回的写字节总计约为其八分之一。为检查这个比例，同一卡再执行 FP32 单遍流式 `y = x + 1`。输入按元素递增，每次计数前先读写另一块 512 MiB 缓冲区，远大于 8 MiB L2，再同步。每种长度都只读取一个输入张量并写出一个同尺寸输出。[流式控制的原始计数](../results/raw/kernels-20261128/native/stream_counters.json) · [派生结果](../results/raw/kernels-20261128/native/stream_evaluated.json)

| 单向逻辑字节数 | SDK 读字节 | SDK 写字节 |
| ---: | ---: | ---: |
| 33,554,432 | 2,115,104 | 4,194,336 |
| 134,217,728 | 8,406,560 | 16,777,248 |
| 268,435,456 | 16,795,168 | 33,554,464 |

这组三档对照中，写方向随负载按约 1/8 增长，读方向约为 1/16。SDK 两个方向的读数都不能直接作为有效载荷字节。这一结果也不足以决定实际物理总线字节数，所以保留原始指标和有效带宽，未给物理 HBM MBU 指定经验倍率。`stall_memory_dependency` 在真实事件上给出约 192.32%，将其输入事件换成零，在离线派生测试中仍给出 96.16%。当前原始记录可用于核对 API 行为，无法从这一百分比还原周期级停顿归因。[计数器采集程序](../tools/profiler/rms_counters.py) · [逐实例派生及零输入核查](../tools/profiler/evaluate_counters.py)

## 把 RMSNorm 放回真实请求

单卡加载指令版 Gemma 4 26B-A4B，服务栈报告 47.42 GiB 模型加载显存和 10.4 GiB 可用 KV。固定 BF16、eager、TP1、Triton Attention、关闭前缀缓存，在同进程切换每层 input_layernorm。原版使用镜像默认 RMSNorm 路径。候选仅接管 512×2816 的连续 BF16 输入，每个候选请求在 30 层各执行一次；7 步后续 decode 走原有路径。[引擎和显存记录](../results/raw/kernels-20261128/gemma/engine.txt) · [替换与命中检查](../kernels/rmsnorm/gemma_request_ab.py)

同一条 512-token 提问请求用贪心解码输出 8 token。每种实现先预热一次，然后各测五次并交错顺序。原版耗时中位数 **540.64 ms**（536.85–548.20 ms），候选 **542.66 ms**（495.32–550.37 ms）。12 条输出全部恰好 8 token，ID 逐位相同，且均包含 Paris。脚本先保存逐条输出，再核对命中次数、长度、token ID 和答案。固定输出长度会继续产生额外文本。两组波动范围重叠，本组结果不足以证明请求提速。其他卡同期运行了独立服务，CPU 与文件系统为共享资源。[逐请求原始记录](../results/raw/kernels-20261128/gemma/request_ab.json) · [12 条记录的独立核验](../results/raw/kernels-20261128/gemma/validation.json)

## 专家矩阵乘怎样利用整张卡

取 8 个专家，各做一组 BF16 的 2816→704 投影。输入已按专家排好，每位专家分别收到 128 或 1024 行。官方入口接收 CPU 的 `int64` 行数表，可以表达各专家行数不等。设备 trace 和当前已安装二进制共同指向多流 BLAS 路径。公开源码能看到主流等待各工作流完成，再返回调用方。计时包含该路径的下发、同步和 GPU 工作。[官方实现](https://github.com/MetaX-MACA/mcoplib/blob/39511c53f37e309128284b5fd0097cbe3ee721de/op/sglang/csrc/moe/grouped_gemm_cuda.cu#L146-L208) · [小批次原始数据](../results/raw/kernels-20261128/gmm128_batched/measurement.json) · [大批次原始数据](../results/raw/kernels-20261128/gmm1024/measurement.json)

| 每专家行数 | 官方，权重 NK | 官方，预转置 KN | 等长专家 batched GEMM，同一份 NK | batched 有用吞吐 |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 504.56 µs | 483.58 µs | 40.31 µs | 100.73 TFLOP/s |
| 1024 | 750.34 µs | 728.10 µs | 178.92 µs | 181.54 TFLOP/s |

预转置 KN 只改权重布局，表中不含一次性转换成本。另一次比较固定 NK 权重和激活布局，把连续激活视作 `[专家, 行, K]` 后调用 strided batched GEMM。以 128 行组为例，4 次官方调用留下 32 条 GEMM kernel 记录，等长分支留下 4 条；两者均覆盖同样的 32 个矩阵积。这个加速依赖各专家行数相等。实际 26B 服务由 `TritonExperts` 调度专家计算，BF16 的 EP2、EP4 设备 trace 记录到 MCTlass 的 `MacaGemmMoe` 内核。每个专家的有效行数由路由决定，现有 trace 没有逐专家行数记录。[官方 trace](../results/raw/kernels-20261128/gmm128_batched/mcoplib_nk.trace.json) · [等长分支 trace](../results/raw/kernels-20261128/gmm128_batched/balanced_bmm_nk.trace.json) · [模型使用的后端](../results/raw/kernels-20261128/gemma/engine.txt) · [源码与设备符号审计](../results/raw/moe-profile/expert-path-audit.json) · [模型内专家路由与通信](07_moe_trace.md)

用同卡 BF16 的 8192³ GEMM 得到 226.94 TFLOP/s，用一次 128 MiB 输入到同尺寸输出的连续拷贝得到 1.231 TB/s（读写合计）。经验转折点为 184.3 FLOP/byte。按激活、权重和输出各搬运一次估算，两种负载的算术强度分别为 104.3、363.4 FLOP/byte。后者位于经验 Roofline 的计算平台区，等长分支达到同卡大矩阵乘参考值的 **80.0%**；小规模官方分组调用则明显落在经验上界下方。分母来自本机实测，厂商额定峰值 MFU 仍待同板卡规格校准。[校准原始记录](../results/raw/kernels-20261128/roofline/calibration.json) · [校准方法](../tools/profiler/calibrate.py)

![单卡经验 Roofline 与两种负载](../results/figures/kernel_roofline.png)

## 复现

在同一主机独立的 Python 3.10 目录里，OneFlow 0.9.0 使用 CPU FP32 重算了同一随机种子生成的全部 BF16 输入。RMSNorm 相对 PyTorch FP32 参考的最大绝对差为 2.86×10⁻⁶，两种专家负载均为 1.43×10⁻⁶。C500 贯穿上述 GPU 性能测试，OneFlow 仅承担独立数值验证。该轮子的导入依赖 cuBLAS 11.11.3.6 和 cuDNN 8.9.6.50 动态库；二者随 OneFlow 放在独立目录，未装入 MACA 推理环境。[OneFlow 计算和输入导出](../kernels/oneflow_reference.py) · [三个形状的实测误差](../results/raw/kernels-20261128/oneflow)

在相同 MACA 软件栈选择一张空闲卡。计时和采集 trace 使用独立循环。脚本保留每轮数值、两个官方扩展的 SHA-256、软件版本与 CPU 参考误差。复现真实请求时，`C500_ATTENTION_OVERRIDE_DIR` 指向已按当前镜像准备好的 Triton Attention 适配目录。

```bash
export CUDA_VISIBLE_DEVICES=0
python -P scripts/c500_triton_attention/prepare.py
export C500_ATTENTION_OVERRIDE_DIR="$PWD/scripts/c500_triton_attention"
export MACA_PATH=/opt/maca
export PATH=/opt/conda/bin:/opt/maca/bin:/opt/maca/mxgpu_llvm/bin:$PATH
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/ompi/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib:${LD_LIBRARY_PATH:-}
run=$(mktemp -d)
python kernels/benchmark.py rms "$run/rms8192" --rows 8192 --tilelang --trace
python kernels/benchmark.py gmm "$run/gmm128_batched" --rows 128 --trace
python kernels/benchmark.py gmm "$run/gmm1024" --rows 1024 --trace
mkdir -p "$run/roofline"
python tools/profiler/calibrate.py "$run/roofline/calibration.json"
bash tools/profiler/collect_rms.sh "$run/native_capture"
python tools/profiler/enumerate_counters.py "$run/mcpti.json"
python tools/profiler/rms_counters.py "$run/counters.json" --tilelang
python tools/profiler/evaluate_counters.py "$run/counters.json" "$run/evaluated.json"
python tools/profiler/rms_counters.py "$run/stream_counters.json" --stream-control
python tools/profiler/evaluate_counters.py "$run/stream_counters.json" "$run/stream_evaluated.json"
python tools/profiler/export_rms_isa.py results/raw/kernels-20261128/compiler/rms_128.cu "$run/rms_128.s"
VLLM_ENABLE_V1_MULTIPROCESSING=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 \
  PYTHONPATH="$C500_ATTENTION_OVERRIDE_DIR:$PWD/kernels/rmsnorm" \
  python kernels/rmsnorm/gemma_request_ab.py /data/models/gemma-4-26B-A4B-it "$run/gemma/request_ab.json"
```

镜像内 mcoplib 为 0.4.13（cdc10b7），TileLang 为 0.1.12+maca，PyTorch 为 2.10.0+metax3.8.2.2。原生 mcTracer 3.8.2.6 记录了 kernel、启动资源以及成功返回的 mcProfilerStart/Stop；当前导出物缺少 CE/RM 逐周期计数。仓库中 trace 保留分析所需的设备事件。需要更新图时，在有 matplotlib 的机器上执行 `python tools/profiler/plot_kernels.py "$run" results/figures`。[测量脚本](../kernels/benchmark.py) · [原生 trace](../results/raw/kernels-20261128/native/rms_mctracer.json)
