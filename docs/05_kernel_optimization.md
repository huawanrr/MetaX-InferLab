# Gemma 4 的两个算子在 C500 上花了多少时间

同一条请求先经过 RMSNorm，随后在 MoE 层把激活交给选中的专家。这两处的性能问题不同。归一化要读写整张激活矩阵，专家矩阵乘还要让足够多的矩阵块同时开工。在单张 C500 上，TileLang 把大批量 RMSNorm 从 167.44 µs 降到 92.92 µs。把它接回 26B-A4B 并逐 token 核对后，512 输入、8 输出的整条请求仍在约 0.54 秒。专家数量和行数整齐时，合并矩阵乘的下发则有明显收益。[算子原始记录](../results/raw/kernels-20261128) · [真实请求](../results/raw/kernels-20261128/gemma/request_ab.json)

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

## 把 RMSNorm 放回真实请求

单卡加载指令版 Gemma 4 26B-A4B，服务栈报告 47.42 GiB 模型加载显存和 10.4 GiB 可用 KV。固定 BF16、eager、TP1、Triton Attention、关闭前缀缓存，在同进程切换每层 input_layernorm。原版使用镜像默认 RMSNorm 路径。候选仅接管 512×2816 的连续 BF16 输入，每个候选请求在 30 层各执行一次；7 步后续 decode 走原有路径。[引擎和显存记录](../results/raw/kernels-20261128/gemma/engine.txt) · [替换与命中检查](../kernels/rmsnorm/gemma_request_ab.py)

同一条 512-token 提问请求用贪心解码输出 8 token。每种实现先预热一次，然后各测五次并交错顺序。原版耗时中位数 **540.64 ms**（536.85–548.20 ms），候选 **542.66 ms**（495.32–550.37 ms）。12 条输出的 token ID 全部逐位相同，均包含 Paris。固定输出长度会继续产生额外文本。两组波动范围重叠，本组结果不足以证明请求提速。其他卡同期运行了独立服务，CPU 与文件系统为共享资源。[逐请求输入、输出、命中计数与耗时](../results/raw/kernels-20261128/gemma/request_ab.json)

## 专家矩阵乘怎样利用整张卡

取 8 个专家，各做一组 BF16 的 2816→704 投影。输入已按专家排好，每位专家分别收到 128 或 1024 行。官方入口接收 CPU 的 `int64` 行数表，可以表达各专家行数不等。设备 trace 和当前已安装二进制共同指向多流 BLAS 路径。公开源码能看到主流等待各工作流完成，再返回调用方。计时包含该路径的下发、同步和 GPU 工作。[官方实现](https://github.com/MetaX-MACA/mcoplib/blob/39511c53f37e309128284b5fd0097cbe3ee721de/op/sglang/csrc/moe/grouped_gemm_cuda.cu#L146-L208) · [小批次原始数据](../results/raw/kernels-20261128/gmm128_batched/measurement.json) · [大批次原始数据](../results/raw/kernels-20261128/gmm1024/measurement.json)

| 每专家行数 | 官方，权重 NK | 官方，预转置 KN | 等长专家 batched GEMM，同一份 NK | batched 有用吞吐 |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 504.56 µs | 483.58 µs | 40.31 µs | 100.73 TFLOP/s |
| 1024 | 750.34 µs | 728.10 µs | 178.92 µs | 181.54 TFLOP/s |

预转置 KN 只改权重布局，表中不含一次性转换成本。另一次比较固定 NK 权重和激活布局，把连续激活视作 `[专家, 行, K]` 后调用 strided batched GEMM。以 128 行组为例，4 次官方调用留下 32 条 GEMM kernel 记录，等长分支留下 4 条；两者均覆盖同样的 32 个矩阵积。加速来自这个等长特例，真实 Gemma 服务用的是 TritonExperts，且路由决定的行数会动态变化。[官方 trace](../results/raw/kernels-20261128/gmm128_batched/mcoplib_nk.trace.json) · [等长分支 trace](../results/raw/kernels-20261128/gmm128_batched/balanced_bmm_nk.trace.json) · [模型使用的后端](../results/raw/kernels-20261128/gemma/engine.txt)

用同卡 BF16 的 8192³ GEMM 得到 226.94 TFLOP/s，用一次 128 MiB 输入到同尺寸输出的连续拷贝得到 1.231 TB/s（读写合计）。经验转折点为 184.3 FLOP/byte。按激活、权重和输出各搬运一次估算，两种负载的算术强度分别为 104.3、363.4 FLOP/byte。后者位于经验 Roofline 的计算平台区，等长分支达到同卡大矩阵乘参考值的 **80.0%**；小规模官方分组调用则明显落在经验上界下方。分母来自本机实测，厂商额定峰值 MFU 仍待同板卡规格校准。[校准原始记录](../results/raw/kernels-20261128/roofline/calibration.json) · [校准方法](../tools/profiler/calibrate.py)

![单卡经验 Roofline 与两种负载](../results/figures/kernel_roofline.png)

## 复现

在同一主机独立的 Python 3.10 目录里，OneFlow 0.9.0 使用 CPU FP32 重算了同一随机种子生成的全部 BF16 输入。RMSNorm 相对 PyTorch FP32 参考的最大绝对差为 2.86×10⁻⁶，两种专家负载均为 1.43×10⁻⁶。C500 贯穿上述 GPU 性能测试，OneFlow 仅承担独立数值验证。该轮子的导入依赖 cuBLAS 11.11.3.6 和 cuDNN 8.9.6.50 动态库；二者随 OneFlow 放在独立目录，未装入 MACA 推理环境。[OneFlow 计算和输入导出](../kernels/oneflow_reference.py) · [三个形状的实测误差](../results/raw/kernels-20261128/oneflow)

在相同 MACA 软件栈选择一张空闲卡。计时和采集 trace 使用独立循环。脚本保留每轮数值、两个官方扩展的 SHA-256、软件版本与 CPU 参考误差。复现真实请求时，`C500_ATTENTION_OVERRIDE_DIR` 指向已按当前镜像准备好的 Triton Attention 适配目录。

```bash
export CUDA_VISIBLE_DEVICES=0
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
VLLM_ENABLE_V1_MULTIPROCESSING=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 \
  PYTHONPATH="$C500_ATTENTION_OVERRIDE_DIR:$PWD/kernels/rmsnorm" \
  python kernels/rmsnorm/gemma_request_ab.py /data/models/gemma-4-26B-A4B-it "$run/gemma/request_ab.json"
```

镜像内 mcoplib 为 0.4.13（cdc10b7），TileLang 为 0.1.12+maca，PyTorch 为 2.10.0+metax3.8.2.2。原生 mcTracer 3.8.2.6 记录了 kernel、启动资源以及成功返回的 mcProfilerStart/Stop；当前导出物缺少 CE/RM 逐周期计数。仓库中 trace 保留分析所需的设备事件。需要更新图时，在有 matplotlib 的机器上执行 `python tools/profiler/plot_kernels.py "$run" results/figures`。[测量脚本](../kernels/benchmark.py) · [原生 trace](../results/raw/kernels-20261128/native/rms_mctracer.json)
