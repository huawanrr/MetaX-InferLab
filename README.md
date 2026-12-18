# MetaX-InferLab

在 4 张 64 GiB 沐曦 C500 上，用同一组固定版本的 Gemma 4 IT 权重追踪推理请求。31B Dense 用来比较单卡、张量并行和流水线并行，26B-A4B 用来观察专家路由与跨卡通信。服务成功的判断同时检查生成内容、token 数和引擎日志。

[技术报告](results/reports/technical-report.md) · [下载 PDF](results/reports/MetaX-InferLab-technical-report.pdf) · [12 项验收结果](results/reports/acceptance.md) · [系统图解](results/reports/figures.md) · [初始基线小结](results/reports/stage-summary.md)

## 四条 8K 请求一起到达，最后一条要等多久

Gemma 4 31B 的 Mooncake 2P2D 服务将两张卡用于预填充（Prefill），另两张用于解码（Decode）。四条请求同时发出，每条输入 8,192 个 token、生成 128 个。只把预填充端匹配的滑窗 Attention 从 3 个流水级调到 1 个，最慢请求的首 token 等待从 **87.973 秒降至 71.293 秒**。按实际完成顺序，四份 KV 分别提前了 4.21、8.39、12.53 和 16.68 秒交给解码端。

![三波正式实验中四次 KV 交接时刻的中位数](results/figures/mooncake-handoffs.png)

| 31B BF16，8K 输入 / 128 输出 | 同期基线 | 优化后 | 变化 |
| --- | ---: | ---: | ---: |
| [Mooncake 单请求，整条响应](results/reports/pd-window-stage1.md) | 34.026 秒 | 29.647 秒 | −12.87% |
| [Mooncake 四并发，全部响应](results/reports/pd-window-stage1-c4.md) | 99.732 秒 | 83.061 秒 | −16.72% |
| [Mooncake 四并发，输出吞吐](results/processed/pd-window-stage1-c4.json) | 5.134 token/s | 6.164 token/s | +20.07% |

两组都由 Mooncake 通过 TCP 传输 KV，每个负载各预热一波、正式测三波。四并发的 12 对正式请求共 1,536 个输出 token ID 完全一致，四篇自然文本的 256 个续写位置也一致。每波 Decode 从外部取得全部 32,768 个提示 token，本地重算为零。可以直接从公开归档复算。[单并发原件](results/raw/pd/window-stage1/) · [四并发原件](results/raw/pd/window-stage1-c4/)

## 其他实测与优化记录

主服务表覆盖 17 个配置与负载组合、612 条正式请求。另有长上下文、调度、算子和分离部署的独立对照。下列各轮使用自己的同期基线，横向比较前可先核对执行模式、并发和缓存设置。[性能口径](docs/10_performance_analysis.md) · [全部主服务数据](results/processed/serving.csv)

TP2 卡对补测已完成：0+1、2+3 对照 0+3、2+1，512/8K 输入各保留三轮正式请求。跨 NUMA 相对同 NUMA 的整请求耗时分别变化 −0.07%、+0.14%，本次单并发负载未显示值得据此换卡的收益。全部配对输出一致；首臂编译缓存及实际 KV 预算与后三臂的差异一并保留。[四组结果、实际线程亲和与复核](results/reports/tp2-topology.md)

[持续优化记录](results/reports/optimization-log.md)按每轮保留基线、测试命令、现场报错、处理过程和性能结论。31B 的 Attention 分块优化已完成同配置四卡服务对照：8K、32K 输入各续写 128 token，单并发三轮正式请求的首 token 延迟中位数分别降低 **6.45%、11.67%**，整条请求耗时降低 **3.71%、10.14%**。两臂启用相同编译和 Graph 配置，所有配对输出 token 一致。候选只处理最大 Q 长恰为 2,048 的目标全局层调用，短输入沿用原实现；本轮先基线、后候选，尚未剥离运行顺序影响。[设备采样、失败尝试与整模型结果](results/reports/attention-prefill.md)

在上述窄 M32 基线上，保留乘加顺序、只把目标调用调整为 8 warps，已完成新的同配置服务对照。32K 首 token 中位延迟 **97.147 → 92.516 秒（−4.77%）**，整条请求 **113.363 → 108.739 秒（−4.08%）**；8K 对应降低 2.85%、1.84%。八对性能输出、固定八题的 220 个参考概率、四篇自然文本的 1,024 个评分与续写均相同。后续在这组单并发长提示范围内以 8-warps 版本为起点；PV 累加候选虽更快，但有已测长文 NLL 回归，保持实验状态。[最新结果、范围与复现](results/reports/attention-prefill.md#第三轮四卡验证8-warps-作为下一轮对照)

在已采用全局 8-warps 的 31B TP4 服务上，完整 H256 滑窗块保持 4 warps、从 3 个流水级改为 1 个，8K、32K 输入的首 token 延迟分别降低 **19.58%、9.34%**，整条请求耗时降低 **10.97%、7.94%**。两臂在每卡 36 GiB 的固定 KV 预算下，每种长度各做三轮正式请求，八道问答和四篇长文的输出与参考分数均一致。此配置作为已测单并发、BF16 编译态 8K/32K 负载的新基线。[从设备采样到服务验证](results/reports/window-attention.md) · [独立复算](results/processed/window-serving-stage1.json)

四并发时，长 Prefill 会与正在 Decode 的请求同批运行。将 H256 滑窗的 1-stage 优化扩到三种实测混合批次后，31B BF16 TP4 在 8K 输入、128 输出的三轮四并发对照中，整波耗时 **55.031 → 49.672 秒（−9.74%）**，输出吞吐 **9.304 → 10.308 token/s（+10.79%）**。性能输出、固定问答和四篇并发长文的参考分数及续写均一致。[四并发实测](results/reports/mixed-window-attention.md)

复连后，给 26B-A4B 的每张卡同样的 **64 MiB KV 预算**，同时提交四条真实请求。三轮下来，BF16 共抢占 6 次，重新调度了 1,002 个已算过的位置；将缓存改为 FP8 E4M3 后，抢占和重算都降为零。两种配置都答对 12 个整数问题，完整 96-token 续写有 8 对一致。[逐请求时间线与三组对照](docs/03_scheduler_preemption.md) · [固定权重下的缓存容量与质量](results/reports/kv-dtype-serving.md)

质量的变化也取决于怎样测。另测 8 道固定问答，BF16 和 FP8 的生成 token ID 全部一致。对 WikiText-2 的 2,048 个参考续文 token 逐位打分，BF16 的平均负对数似然为 5.5004，FP8 单位缩放为 5.6894，独立提示校准的逐层固定缩放为 5.6152，原生逐 token/head 缩放为 5.6626。[自然文本取样](results/reports/wikitext-kv.md) · [四组缩放实测](results/reports/kv-scales.md)

计划中的具体实验变量、已经观测到的故障和可选模型扩展另有逐项记录。NIXL 设备缓冲的旧故障已追到生产端 UCX/TCP 的 CPU 复制路径，并复核了混合缓存的错误上报分支。[实测覆盖与余项](results/reports/remaining-tests.md) · [NIXL 故障审计](results/reports/nixl-transport-audit.md)

## 从一条实测结果读起

31B 把 512 个输入 token 续写为 128 个输出 token，并发为 4 时，TP2 和 TP4 的聚合输出吞吐分别为 **65.14 和 102.75 token/s**。每个配置跑三轮，每轮 12 个正式请求。两组都使用经过数值校验的 Triton Attention tile 调整；这个比较衡量同一调整下的扩卡效果。[两卡原始数据](results/raw/baselines/31b-tp2/) · [四卡原始数据](results/raw/baselines/31b-tp4/)

![同一请求长度下的两卡及四卡吞吐与首 token 延迟](results/figures/31b-tp-scaling.png)

同一份 26B 权重还回答了两个更具体的问题。重复一个 1536-token 提示时，开启前缀缓存让首 token 等待中位数从 **520.25 降到 88.46 ms**。替换 RMSNorm 时，8192 行的独立算子从 **167.44 降到 92.92 µs**，但在 512 输入、8 输出的真实生成请求中，两个版本的中位耗时分别为 540.64 和 542.66 ms，生成 token ID 完全一致。[前缀实验](results/reports/kv-serving.md) · [算子与模型内 A/B](docs/05_kernel_optimization.md)

| 想核对的内容 | 证据入口 |
| --- | --- |
| 四卡拓扑、软件版本和模型 revision | [硬件与软件](docs/01_hardware.md) · [实机清单](configs/hardware/c500-4x.json) |
| 从 HTTP 请求走到调度、KV 分配和模型 | [请求执行链路](docs/02_vllm_architecture.md) |
| Global / Sliding Window 两类层的缓存占用 | [KV 估算和实测](docs/03_kv_cache.md) |
| 为什么原版后端需要单独验收 | [Attention 数值与资源限制](docs/04_attention.md) |
| 算子快了多少，生成请求有没有跟着变快 | [RMSNorm、Grouped GEMM 与真实请求](docs/05_kernel_optimization.md) |
| 张量并行、流水线并行和多副本怎样分工 | [各配置的请求与设备记录](docs/06_parallelism.md) |
| 专家负载如何影响通信 | [路由与 DeepEP 微基准](docs/07_moe.md) · [服务里的设备 trace](docs/07_moe_trace.md) |
| Decode 怎样使用 Prefill 传来的 KV | [分离部署与逐轮计数](docs/08_pd_disaggregation.md) · [2K–32K 六格对照](results/reports/pd-long-context.md) · [断流与恢复](results/reports/pd-active-cancel.md) |
| 同一层跨 GPU 拆开是否划算 | [Attention / FFN 四卡原型](docs/09_af_disaggregation.md) |
| 哪些结果能放在同一张表里 | [性能分析与测量范围](docs/10_performance_analysis.md) · [基线清单](results/reports/baseline-inventory.md) |

## 在同版镜像上复现

先准备相同 revision 的 IT 权重，核对机器上的模型目录和空闲卡。下例按顺序启动 26B TP4、TP4+EP4，各做两道语义测试、预热和三轮正式压测，原始文件写到新目录。仅需 Python、vLLM-MetaX 及其对应 MACA 镜像；生成图表另外用到 Matplotlib。

```bash
cd /data/MetaX-InferLab/repo
python tools/topology/collect.py
python tools/topology/verify_models.py /data/models --full
python -P scripts/c500_triton_attention/prepare.py
mkdir -p results/reruns
run=$(mktemp -d "$PWD/results/reruns/moe-XXXXXXXX")
bash scripts/run_moe_comparison.sh "$run"
```

[项目计划原文](docs/project-plan.md)列出了整个研究范围。历史运行的模型响应、三轮压测、启动命令、失败记录和按源文件散列提取的日志片段位于 [results/raw/baselines](results/raw/baselines/)。由本轮新增的测量单独存档。

首次使用新下载或重新复制的权重，可用示例中的 `--full` 逐分片核对 SHA-256。默认快速模式复核权重分片大小及配置、索引和 tokenizer 的散列值。本次复连完成了 18 个文件的全量核验。[冻结清单](configs/models/verified-files.json) · [完整核验记录](results/raw/inventory/full-model-check.txt) · [快速核对记录](results/raw/inventory/files-checked.txt)
