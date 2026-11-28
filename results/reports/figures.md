# 四张 C500 上，一条请求怎样走到下一枚 token

两页机制图沿同一条请求展开。读第一张先确定模型层和缓存在哪张卡上，再看第二张在什么地方需要把数据交给另一张卡。最后两张实测图用于对照算子的计算量、带宽和启动资源。

## 从机器到缓存

![四幅图分别表示 C500 NUMA、vLLM 请求路径、两款模型层型，以及在第 4096 个位置的缓存区间](../figures/topology-request-cache.png)

上排左图是实机拓扑，右图是一次生成步涉及的服务组件。下排左图把两款模型按每六层一组展开，右图固定一条 4096-token 的 26B TP4 请求，只画仍有用的 K/V。物理页池还要给其他请求和在途 Prefill 留空间。[硬件采集](../../docs/01_hardware.md) · [实机请求链路](../../docs/02_vllm_architecture.md) · [模型配置与缓存推导](../../docs/03_kv_cache.md)

## 从一张卡交给另一张卡

![四幅图分别表示并行分工、专家派发与回收、NIXL 握手及 A/F 激活往返](../figures/parallel-experts-handoffs.png)

左上用两个 rank 表示四种分工，具体实测包含 2 卡和 4 卡。右上跟踪 26B 的一行激活，左下是 31B 主机缓冲配置的一次 KV 交接，右下是合成单层中 A0/A1 到 F0/F1 的双向通信。[并行实验](../../docs/06_parallelism.md) · [设备上的专家调用](../../docs/07_moe_trace.md) · [KV 交接](../../docs/08_pd_disaggregation.md) · [A/F 数值验证](../../docs/09_af_disaggregation.md)

## 同一张卡上，算子用到了哪些资源

![按最少读写字节估算算术强度，比较八个等长专家使用 grouped 和 batched GEMM 的表现](../figures/kernel_roofline.png)

Roofline 的两个参考值来自同卡 BF16 GEMM 和拷贝测试。点横坐标按最少操作数字节数计算，纵坐标是有效 FLOP/s。[校准数据](../raw/kernels-20261128/roofline/calibration.json) · [实验及适用条件](../../docs/05_kernel_optimization.md)

![不同算子启动的每线程寄存器、共享内存与 profiler 估算的占用率](../figures/kernel_launch_resources.png)

每线程寄存器数和每次启动共享内存来自 Kineto 记录。右栏是 profiler 的占用率估计，须结合实际延迟解读。[启动资源与硬件计数器](../../docs/05_kernel_optimization.md) · [机制图生成代码](../../tools/report_generator/system_figures.py) · [实测图生成代码](../../tools/profiler/plot_kernels.py)
