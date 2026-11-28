# 官方实现、适配和实验基线

本项目从两个不同的起点比较。服务侧先保留未经修改的镜像在同一套 Gemma 4 权重上的结果，再固定 Attention 兼容调整，比较 TP、PP、DP、EP 和 PD 配置。算子侧直接调用镜像的 mcoplib 入口，比较同形状、同精度的候选实现。

| 对象 | 实机入口与冻结版本 | 可复核结果 |
| --- | --- | --- |
| 31B Dense | Google IT revision `842da379`，vLLM 0.28.0，MetaX 插件构建 `666b8f` | [原版 Triton 资源失败](../raw/baselines/31b-stock-triton/) · [原版 Flash 生成验收失败](../raw/baselines/31b-stock-flash/check_math.json) · [tile 修正后的 TP2](../raw/baselines/31b-tp2/) |
| 26B-A4B MoE | Google IT revision `4d7ae498`，同一引擎 | [TP4](../raw/baselines/26b-tp4/) · [TP4+EP4](../raw/baselines/26b-tp4-ep4/) · [DP4+EP4 DeepEP](../raw/baselines/26b-dp4-ep4/) |
| Global / Sliding Window Attention | vLLM `triton_unified_attention.py`，安装文件指纹在硬件清单中 | [原版与 512 维 tile 修正的误差](../raw/baselines/attention-probe/) · [缓存容量重算](../../docs/03_kv_cache.md) |
| RMSNorm / Grouped GEMM | mcoplib 0.4.13、构建 `cdc10b7`；对照 TileLang、不同权重布局和固定等长专家批处理 | [两例正确性、时间、资源和适用形状](../../docs/05_kernel_optimization.md) · [设备原始记录](../raw/kernels-20261128/) |
| MCCL / DeepEP | PyTorch-MACA 的 `nccl` 接口；DeepEP 高吞吐入口与安装版本按实机锁定 | [AllReduce、All-to-All](../raw/baselines/collectives/metrics.json) · [均衡和热点专家](../raw/baselines/deepep/metrics.json) |
| Mooncake / NIXL | 两侧各自加载 TP2 模型，保留引擎传输元数据与收发端计数 | [Mooncake 的逐轮接收证据](../../docs/08_pd_disaggregation.md) · [NIXL 实验入口](../../distributed/pd/run_nixl.sh) |
| MACA 分析工具 | mcTracer、Kineto 设备事件、编译器资源和同卡性能校准 | [原生 trace 与编译器输出](../raw/kernels-20261128/) · [计量范围](../../docs/05_kernel_optimization.md) |

主模型使用同一持久卷的 BF16 IT 权重。可核对模型配置、权重索引和工具代码的来源；vLLM 和 vLLM-MetaX 的版本号分别记录。镜像未暴露 registry digest，部分官方包仅提供短构建号。源码文件散列可用于日后判断安装内容是否漂移。[实机清单](../../configs/hardware/c500-4x.json) · [模型配置](../../configs/models/) · [vLLM-MetaX 官方项目](https://github.com/MetaX-MACA/vLLM-metax) · [mcoplib 官方项目](https://github.com/MetaX-MACA/mcoplib)

原始基线的 `*.excerpt.txt` 是从完整日志按相关行提取的文本，首行给出源文件 SHA-256。原服务运行目录保存在持久卷 `/data/C500-MoE-PDServe/experiments/`，本轮新增运行保存在 `/data/MetaX-InferLab/`。详细请求、原始计数以及运行状态可用于重新计算报告。
