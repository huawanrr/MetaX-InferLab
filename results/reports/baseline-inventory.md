# 官方实现、适配和实验基线

本项目从两个不同的起点比较。服务侧先保留未经修改的镜像在同一套 Gemma 4 权重上的结果，再固定 Attention 兼容调整，比较 TP、PP、DP、EP 和 PD 配置。算子侧直接调用镜像的 mcoplib 入口，比较同形状、同精度的候选实现。

后续 31B TP4 compiled、单并发、8K/32K 长提示实验，已依次验收窄 M32 和 `warps8_q2048`。当前该范围的优化起点为后者，模块 SHA-256 为 `d3e60b5b8fdf9002e5ed6f9cdf08950b5253c5a0ae5083f7174af5a8a2e2063b`。历史对照继续使用各自冻结模块，PV 累加分支仍为实验候选。[来源清单](../raw/attention-prefill/serving-warps8-q2048/modules/manifest.json) · [配对结果与未测范围](attention-prefill.md#第三轮四卡验证8-warps-作为下一轮对照)

| 对象 | 实机入口与冻结版本 | 可复核结果 |
| --- | --- | --- |
| 31B Dense | Google IT revision `842da379`，vLLM 0.28.0，MetaX 插件构建 `666b8f`。原版未能取得可用的 TP4 服务吞吐。在相同 tile 调整下比较 TP2/TP4 | [原版 Triton 资源失败](../raw/baselines/31b-stock-triton/) · [原版 Flash 生成验收失败](../raw/baselines/31b-stock-flash/check_math.json) · [TP2](../raw/baselines/31b-tp2/) · [TP4](../raw/baselines/31b-tp4/) · [原生四副本、串行加载权重](../raw/parallel/31b-dp4/) |
| 26B-A4B MoE | Google IT revision `4d7ae498`，同一引擎。DP1 的专家分片对照和模型内 DeepEP 分开计量 | [TP4](../raw/baselines/26b-tp4/) · [TP4+EP4](../raw/baselines/26b-tp4-ep4/) · [DP4+EP4 DeepEP](../raw/baselines/26b-dp4-ep4/) · [EP2 设备事件](../raw/moe-profile/ep2/) · [TP2+DP2+EP4 服务](../raw/parallel/26b-tp2-dp2-ep4/) · [EP4 设备事件](../raw/moe-profile/ep4/) |
| Global / Sliding Window Attention | vLLM `triton_unified_attention.py`，安装文件指纹在硬件清单中。BF16 服务实测与 BF16 / FP8 页访问数值结果分别记录 | [原版与 512 维 tile 修正的误差](../raw/baselines/attention-probe/) · [非连续页数值](../raw/attention/paged-kv-cases.json) · [缓存容量重算](../../docs/03_kv_cache.md) |
| RMSNorm / Grouped GEMM | mcoplib 0.4.13、构建 `cdc10b7`。对照 TileLang、不同权重布局和固定等长专家批处理 | [两例正确性、时间、资源和适用形状](../../docs/05_kernel_optimization.md) · [设备原始记录](../raw/kernels-20261128/) |
| MCCL / DeepEP | PyTorch-MACA 的 `nccl` 接口。DeepEP 高吞吐入口与安装版本按实机锁定 | [AllReduce、All-to-All](../raw/baselines/collectives/metrics.json) · [均衡和热点专家](../raw/baselines/deepep/metrics.json) |
| Mooncake / NIXL | 两侧各自加载 TP2 模型。Mooncake TCP 在两个模型上均实现远端 KV 消费。NIXL 主机缓冲在 31B 上成功，GPU 直接注册路径出现 UCX 错误 | [Mooncake 的逐轮接收证据](../../docs/08_pd_disaggregation.md) · [NIXL 主机缓冲](../raw/pd/31b-nixl-host/requests/) · [GPU 配置失败的请求](../raw/pd/31b-nixl-device/requests/round-1.json) |
| MACA 分析工具 | mcTracer 3.8.2.6、MCPTI、Kineto 设备事件、编译器资源及 ISA，并用同卡大矩阵乘与拷贝作经验校准 | [原生 trace 与 MCPTI](../raw/kernels-20261128/native/) · [指令计数与机器码哈希](../raw/kernels-20261128/compiler/isa.json) · [指标解释](../../docs/05_kernel_optimization.md) |
| 数值参考 | 独立环境 OneFlow 0.9.0 在 CPU 上以 FP32 验证 RMSNorm 和两档 Grouped GEMM。输入由同一组 BF16 样本导出 | [独立环境](../raw/kernels-20261128/oneflow/environment.json) · [三个形状的误差](../raw/kernels-20261128/oneflow/) |

主模型使用同一持久卷的 BF16 IT 权重。可核对模型配置、权重索引和工具代码的来源。vLLM 和 vLLM-MetaX 的版本号分别记录。镜像未暴露 registry digest，部分官方包仅提供短构建号。源码文件散列可用于日后判断安装内容是否漂移。[实机清单](../../configs/hardware/c500-4x.json) · [模型配置](../../configs/models/) · [vLLM-MetaX 官方项目](https://github.com/MetaX-MACA/vLLM-metax) · [mcoplib 官方项目](https://github.com/MetaX-MACA/mcoplib)

原始基线的 `*.excerpt.txt` 是从完整日志按相关行提取的文本，首行给出源文件 SHA-256。原服务运行目录保存在持久卷 `/data/C500-MoE-PDServe/experiments/`，本轮新增运行保存在 `/data/MetaX-InferLab/`。详细请求、原始计数以及运行状态可用于重新计算报告。

逐项判断可从 12 项验收表回查，包含各配置能说明的结果和测量边界。[最终验收对照](acceptance.md)
