# 四卡资源与软件环境

2026 年 11 月 28 日重新登录实验实例后，PyTorch 枚举出四张 MetaX C500。每张卡的 `mx-smi` 标称容量是 65,536 MiB，PyTorch 暴露 68,283,269,120 字节（63.59 GiB）。四份模型副本各自受所在 GPU 的这个限额约束。[实机清单](../configs/hardware/c500-4x.json)

| GPU | NUMA 节点 | 拓扑内的 CPU 亲和范围 | 同节点邻卡 |
| --- | --- | --- | --- |
| 0、1 | 0 | 0–31、64–95 | 0 ↔ 1，NODE |
| 2、3 | 1 | 32–63、96–127 | 2 ↔ 3，NODE |

跨组的四种卡对均显示 SYS。12 个有向卡对的 peer-access 查询全部通过。调度器可见 CPU 亲和范围、peer-access 能力和集合通信测出的时间分别记录。容器未暴露 `/dev/infiniband`；Mooncake 和 NIXL 的实际传输证据见分离部署报告。[硬件采集器](../tools/topology/collect.py) · [集合通信样本](../results/raw/baselines/collectives/metrics.json)

## 推理用的模型和环境

| 组件 | 实机版本或固定标识 |
| --- | --- |
| 驱动 / MACA | 3.9.35 / 3.8.2.6 |
| PyTorch / vLLM | 2.10.0+metax3.8.2.2 / 0.28.0 |
| vLLM-MetaX / mcoplib | 构建标识 `666b8f` / `cdc10b7`，完整版本在清单中 |
| 31B Dense | `google/gemma-4-31B-it`，revision `842da3794eaa0b77d5f08bae87a17459d91ff475` |
| 26B-A4B MoE | `google/gemma-4-26B-A4B-it`，revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` |

模型采用持久卷上已校验的 IT 权重，服务按 BF16、纯文本运行。软件清单同时保存 vLLM 安装文件的 SHA-256 和 TileLang、MCCL 库、DeepEP、NIXL、Mooncake 的可见状况。容器镜像的 registry digest 未暴露，主机 CPU 型号字段按容器报告原样保存。重新采集使用 `python tools/topology/collect.py`。[31B 固定版本](https://huggingface.co/google/gemma-4-31B-it/tree/842da3794eaa0b77d5f08bae87a17459d91ff475) · [26B 固定版本](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52)

复连后再次从持久卷读取两款模型的 18 个文件，与上述两个 revision 的冻结清单逐项比较。四个 safetensors 分片合计 114,158,348,164 字节，全部通过完整 SHA-256 校验。其余 14 个配置、索引和 tokenizer 文件按清单中的 SHA-256 或 Git blob SHA-1 核验。驱动、MACA 版本、列入清单的软件包版本、四个 vLLM 安装源文件的散列及四卡 PCI/NUMA 归属也与上轮一致。[完整文件校验](../results/raw/inventory/full-model-check.txt) · [期望散列和文件大小](../configs/models/verified-files.json) · [复连环境对照](../results/raw/inventory/resumed-environment.json)

## 一张卡上的显存去了哪里

| 服务配置 | 日志报告权重 GiB | 可分给 KV 的 GiB | 引擎报告的 token 容量 |
| --- | ---: | ---: | ---: |
| 31B TP2 | 29.08 | 22.22 | 68,207 |
| 31B TP4 | 14.81 | 37.29 | 228,978 |
| 26B TP4 | 12.21 | 39.75 | 873,893 |
| 26B TP4+EP4 | 12.21 | 39.74 | 873,759 |

这些值取自启动日志中报告的 worker 和引擎。各卡的采样峰值另见 `gpu_peaks`。峰值包含权重、缓存池、通信、激活以及运行时预留，不能将与前两列的差额一概计作 workspace。31B TP1 的 0.85 预算启动在缓存初始化时失败；本轮 0.97 + eager 的结果另列在并行报告。[31B TP2](../results/raw/baselines/31b-tp2/metrics.json) · [31B TP4](../results/raw/baselines/31b-tp4/metrics.json) · [26B TP4](../results/raw/baselines/26b-tp4/metrics.json) · [26B EP4](../results/raw/baselines/26b-tp4-ep4/metrics.json)

各 rank 在 profiling 后得到的缓存预算稍有差别。31B TP4 完成捕获后，从 rank 0 到 rank 3，各自记录 **37.29、37.86、37.86、37.79 GiB** 可用预算。引擎按各 rank 可供分块的数量取最小值；同形 rank 最终各分配约 37.294 GiB 缓存池。rank 0 另记 0.12 GiB 激活峰值和 0.07 GiB graph。逐卡记录保留了启动可用显存、权重与非 Torch 内存合计、激活、graph、KV 预算六个字段和原始行号。[31B 两卡](../results/raw/baselines/31b-tp2/worker-memory.json) · [31B 四卡](../results/raw/baselines/31b-tp4/worker-memory.json) · [26B 四卡](../results/raw/baselines/26b-tp4/worker-memory.json) · [26B 四卡专家分片](../results/raw/baselines/26b-tp4-ep4/worker-memory.json)
