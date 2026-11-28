# MetaX-InferLab：基于 4×MetaX C500 的官方基线驱动型推理优化研究

> 项目定位：面向推理引擎工程师的长期工程项目。以 4 张 64GB MetaX
> C500（总物理显存 256GB）为实验平台，以 vLLM-MetaX 为推理引擎，围绕
> Gemma 4 Dense / MoE 两种架构，研究 KV Cache、TP/PP/DP/EP、PD
> 分离、Attention 变体、GPU Kernel Profiling 与性能优化。
>
> 版本说明：模型支持、MACA 算子支持、通信后端和 NIXL Connector
> 均随软件版本变化。本文中的配置是实验候选，不代表当前镜像已经全部支持。开始实验前必须固定
> Driver、MACA SDK、PyTorch、vLLM-MetaX、TileLang、算子库和模型
> Revision。

------------------------------------------------------------------------

## 0. 项目结论与模型调整

原计划中的 Qwen3-8B 不再作为主实验模型。8B 可以用于快速 smoke
test，但不作为项目的主要模型基准。

最终采用 **Gemma 4 双模型组合**：

  -----------------------------------------------------------------------------------------------
  模型                      架构              项目角色          重点研究
  ------------------------- ----------------- ----------------- ---------------------------------
  Gemma 4 31B               Dense，约 30.7B   Dense 主基准      TP、PP、DP、KV Cache、Graph、PD
                            参数                                分离

  Gemma 4 26B-A4B           MoE，约 25.2B     MoE 主模型        EP、All-to-All、Router、Grouped
                            总参数、约 3.8B                     GEMM、负载均衡、Hybrid Attention
                            激活参数                            

  Qwen3.5-35B-A3B（可选）   Hybrid            扩展研究模型      Gated DeltaNet、Recurrent
                            Attention + MoE                     State、MTP

  DeepSeek-V3.2（可选）     Sparse            专项算法研究      DSA Indexer、Top-K、Sparse KV
                            Attention + MoE                     Gather、MLA
  -----------------------------------------------------------------------------------------------

### 为什么选择 Gemma 4 31B + 26B-A4B

1.  **31B Dense** 提供不含 MoE 专家路由的对照组，适合研究 TP/PP/DP、KV
    Cache、Prefill/Decode、Graph Replay。
2.  **26B-A4B MoE** 与 Dense 模型规模接近，但计算路径不同，适合研究
    EP、All-to-All、专家负载和 Grouped GEMM。
3.  两者都具有 Hybrid Attention 设计，可以研究 Sliding Window 与 Global
    Attention 的 KV Cache 管理差异。
4.  4×64GB 可以支持四卡分片实验，也能探索两套 TP=2 实例组成的
    2P2D，但必须为每个实例分别计算权重、KV Cache、Workspace 和通信
    Buffer。

官方 Gemma 4 文档列出的模型参数和近似推理内存（包含约 20%
额外加载开销）：

  模型                BF16 近似内存   FP8/SFP8 近似内存   Q4 近似内存
  ----------------- --------------- ------------------- -------------
  Gemma 4 26B-A4B            57.7GB              28.8GB        14.4GB
  Gemma 4 31B                69.9GB              34.9GB        17.5GB

注意：这些是官方模型家族页面的近似值，不是 C500
上的实测显存。量化格式是否可用还取决于 MACA Kernel、权重格式和
vLLM-MetaX 版本。

模型资料： - Gemma 4 总览：https://gemma.ai/models/gemma-4/ - Gemma 4
31B：https://huggingface.co/google/gemma-4-31B - Gemma 4
26B-A4B：https://huggingface.co/google/gemma-4-26B-A4B - Gemma 4
Technical Report：https://arxiv.org/abs/2607.02770

------------------------------------------------------------------------

# 1. 项目目标与最终交付

## 1.1 一句话介绍

基于 vLLM-MetaX，在 4×MetaX C500 上构建可复现的分布式推理实验平台，围绕
Gemma 4 Dense / MoE 模型，研究 KV Cache、TP/PP/DP/EP、PD 分离和
Attention/FFN 分离，并使用 MACA Profiling 工具分析和优化关键 Kernel
与通信路径。

## 1.2 项目要证明的能力

  -------------------------------------------------------------------------------
  能力                                需要拿出的证据
  ----------------------------------- -------------------------------------------
  推理引擎源码理解                    API → EngineCore → Scheduler → ModelRunner
                                      → Worker → Kernel 执行链路图

  KV Cache                            Block 管理、Prefix Cache、Hybrid Cache
                                      实验和显存估算器

  GPU Kernel                          OneFlow 参考实现、正确性测试、TileLang
                                      Kernel、MFU/MBU/寄存器/Occupancy 分析

  分布式推理                          TP/PP/DP/EP 配置与扩展性实验

  MoE                                 Router、Dispatch、All-to-All、Grouped
                                      GEMM、Combine 分段 Profiling

  PD 分离                             2P2D 真实 KV Transfer、TTFT/TPOT/带宽对比

  A/F 分离                            静态 Attention/FFN 跨 GPU PoC、Hidden
                                      States 传输分析

  工程能力                            自动化
                                      Benchmark、配置、原始数据、可复现实验脚本

  基线与优化验证                      官方实现复现、原始数据、Profiling、优化前后对照
  -------------------------------------------------------------------------------

## 1.3 最终成果结构

1.  `MetaX-InferLab`：独立实验仓库，包含
    Benchmark、实验配置、工具和报告。
2.  `vLLM-MetaX`：官方推理引擎实现与系统级 Baseline。
3.  `mcoplib`、`TileOPs-Metax` / `tilelang-metax`：作为官方算子实现、Spec、Reference 和测试基线。
4.  技术报告：硬件拓扑、KV Cache、Attention、Kernel、并行策略、PD/A-F 分离。
5.  简历成果：真实测试数据、Profiler 原始证据、优化前后对照和可复现实验脚本。

------------------------------------------------------------------------

# 2. 硬件资源与显存规划

## 2.1 资源概况

-   GPU：4×MetaX C500
-   单卡 HBM：64GB
-   物理显存总量：256GB
-   软件栈：MACA、PyTorch-MACA、vLLM-MetaX、MCCL、TileLang-MetaX、相关算子库

**256GB 是四张 GPU 的物理显存容量之和，不是一个自动合并的统一显存池。**
每张 GPU 的权重分片、KV Cache、Activation、Workspace、通信 Buffer 和
Runtime 开销仍受单卡 64GB 限制。

## 2.2 参数量对应的纯权重估算

近似公式：

`Weight Memory ≈ Parameter Count × Bytes per Parameter`

    参数规模   BF16/FP16 纯权重   INT8 纯权重   INT4 纯权重
  ---------- ------------------ ------------- -------------
         26B               52GB          26GB          13GB
         31B               62GB          31GB        15.5GB
         35B               70GB          35GB        17.5GB
         70B              140GB          70GB          35GB
        100B              200GB         100GB          50GB

这是十进制单位的理论估算，不含 Scale、Embedding 特殊布局、KV
Cache、Workspace、Runtime、通信 Buffer 和加载峰值。Gemma
官方页面给出的近似推理内存包含额外加载开销，因此会高于纯参数计算。

## 2.3 Gemma 4 两个主模型的部署判断

### Gemma 4 31B Dense

-   官方 BF16 近似推理内存约 69.9GB，单卡 64GB 不建议作为默认配置。
-   TP=2：权重平均约 35GB/卡（仅作均匀切分估算）。
-   TP=4：权重平均约 17.5GB/卡（仅作均匀切分估算）。
-   PP=2 / PP=4：按层切分，但每个 Stage 的层权重和计算量不一定均匀。
-   2P2D：P 侧和 D 侧各需要一套模型实例及其权重分片，TP=2
    时每个实例占用两张卡；每张卡还需要为 KV Cache、Activation、Workspace
    留空间。

### Gemma 4 26B-A4B MoE

-   官方 BF16 近似推理内存约
    57.7GB，单卡即使理论上可能加载，也几乎没有足够的运行余量，不建议作为单卡主配置。
-   TP=4：作为四卡基准候选。
-   EP=4：专家分布到四个 Rank，但非专家层、Attention、Embedding
    等如何分布由实现决定，不能简单把总参数除以四。
-   TP=2 + DP=2 + EP=4：值得研究的混合并行候选，必须确认 vLLM-MetaX 当前
    EP Group、Attention Group 和通信后端支持情况。
-   PP=2 + TP=2：用于研究层切分与层内通信的权衡。

## 2.4 显存预算必须拆分

每卡显存预算至少分为：

`M_total = M_weights + M_KV + M_activations + M_workspace + M_communication + M_runtime`

实验时记录： - 模型加载完成后的已用显存。 - KV Cache 可分配容量。 - 最大
Context Length。 - 不同 Concurrency 下的显存变化。 - Graph Capture
的额外显存。 - EP / TP 通信 Buffer。 - Kernel Warmup 和 Autotune
的临时显存。

不能仅凭总参数量判断模型能否运行。

## 2.5 第一个硬件盘点任务

``` bash
mx-smi
mx-smi topo -n
numactl -H
lscpu
lspci -tv
```

检查 PyTorch 设备：

``` bash
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda api available:", torch.cuda.is_available())
print("device count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i))
    print("memory:", torch.cuda.mem_get_info(i))
PY
```

记录软件版本：

``` bash
python -m pip list | grep -Ei \
'vllm|metax|maca|tilelang|triton|deep.ep|flash.attn|mcop'
```

记录 Driver、MACA SDK、PyTorch、vLLM-MetaX
Commit、TileLang、MCOPLIB、MCCL、Docker Image Tag 和 Python 版本。

------------------------------------------------------------------------

# 3. 模型实验矩阵

## 3.1 主模型一：Gemma 4 31B Dense

用途： - Dense 推理基准。 - TP / PP / DP 扩展性。 - Paged KV Cache。 -
Hybrid Attention 中 Global / Sliding Window Cache 的影响。 - Eager /
Graph Replay。 - PD 分离。 - 不含 MoE 路由的通信基准。

建议实验： - TP=2、TP=4。 - PP=2、PP=4（检查支持和模型分层）。 -
DP=2、DP=4（每个副本需要完整模型，容量与精度需核实）。 - TP=2 + PP=2。 -
2P2D：Prefill TP=2、Decode TP=2。

## 3.2 主模型二：Gemma 4 26B-A4B MoE

官方架构信息： - 总参数约 25.2B。 - 激活参数约 3.8B。 - 30 层。 - 128 个
Routed Experts。 - 每 Token 激活 8 个 Routed Experts，另有 1 个 Shared
Expert。 - Sliding Window 为 1024 tokens。 - Context Length 为 256K。 -
Hybrid Attention。

用途： - Router / Top-K。 - EP=2/4。 - All-to-All。 - Expert Load
Balance。 - Grouped GEMM。 - Hybrid KV Cache。 - TP / EP 混合并行。 -
MoE 通信计算重叠。

模型卡：https://huggingface.co/google/gemma-4-26B-A4B

## 3.3 扩展模型：Qwen3.5-35B-A3B

仅在 Gemma 主线稳定后加入： - Gated DeltaNet / Recurrent State。 - Full
Attention 与 Recurrent Attention 混合。 - MoE。 - MTP。 - State Cache
生命周期。 - GDN Prefill / Decode Kernel。

不要在第一阶段同时维护三个大型模型的适配。

## 3.4 专项模型：DeepSeek-V3.2

作为算法与 Kernel 研究对象： - DSA Indexer。 - Top-K 稀疏选择。 - Sparse
KV Gather。 - MLA。 - Sparse Attention。 - MoE。

不把完整模型在四卡 C500 上跑通作为主项目的前置条件。

------------------------------------------------------------------------

# 4. 并行策略：TP / PP / DP / EP / PD

## 4.1 各种并行方式的作用

  -----------------------------------------------------------------------------------------------
  并行方式          切分对象              核心问题             关键通信
  ----------------- --------------------- -------------------- ----------------------------------
  TP                层内矩阵、Attention   单层计算和通信开销   AllReduce / AllGather /
                    Head                                       ReduceScatter

  PP                Transformer 层        Stage 均衡、Pipeline P2P Activation Transfer
                                          Bubble               

  DP                模型副本和请求        服务吞吐、负载均衡   请求调度；训练场景还涉及梯度同步

  EP                MoE Experts           专家负载与跨卡分发   All-to-All

  CP                Context / Sequence    长上下文切分         序列相关通信

  PD                Prefill / Decode 实例 TTFT / TPOT 隔离     KV Transfer
  -----------------------------------------------------------------------------------------------

## 4.2 四卡基础实验矩阵

  实验                 模型                     GPU 目的
  -------------------- -------------------- ------- --------------------------
  TP=2                 Gemma 4 31B                2 Dense 双卡基准
  TP=4                 Gemma 4 31B                4 Dense 四卡扩展
  PP=2                 Gemma 4 31B                2 Pipeline 基础
  PP=4                 Gemma 4 31B                4 Pipeline 扩展
  TP=2 + PP=2          Gemma 4 31B                4 层内与层间并行权衡
  TP=4                 Gemma 4 26B-A4B            4 MoE TP 基准
  EP=4                 Gemma 4 26B-A4B            4 MoE 专家并行
  TP=2 + DP=2 + EP=4   Gemma 4 26B-A4B            4 混合并行候选
  DP=2 / DP=4          Gemma 4 31B            2 / 4 副本吞吐扩展，需核对显存
  2P2D                 Gemma 4 31B 或 MoE       2+2 KV Transfer

注意： - 31B Dense 单卡 BF16 不应默认假设可用。 - DP=4
意味着四份完整模型副本，不是四卡共享一份权重。 - EP=4
并不代表所有模型权重平均分为四份。 - TP2+DP2+EP4
是并行组关系的候选配置，具体需检查 vLLM-MetaX 的实现和模型支持。 -
不要把不受支持的配置作为验收前提。

## 4.3 TP 实验

源码入口： - `vllm/distributed/parallel_state.py` -
`vllm/distributed/device_communicators/` -
`vllm/model_executor/layers/linear.py` - `vllm_metax/distributed/`

研究： - Column Parallel Linear。 - Row Parallel Linear。 - QKV
Projection。 - Attention Output Projection。 - MLP Linear。 - AllReduce
/ ReduceScatter / AllGather。 - Rank Mapping。

实验： - TP=2 与 TP=4。 - 不同 Prompt Length。 - 不同 Output Length。 -
不同 Concurrency。 - Prefill 与 Decode 分开计时。 - 通信时间占比。

## 4.4 PP 实验

研究： - Layer Partition。 - Stage Balance。 - Microbatch。 - Pipeline
Bubble。 - 1F1B（如果当前推理实现适用）。 - Activation Transfer。 -
Stage 间显存占用。

实验： - PP=2、PP=4。 - TP2+PP2。 - 不同 Layer 分配策略。 - 每 Stage
计算时间。 - Stage 间传输时间。 - Pipeline 利用率。

## 4.5 DP 实验

研究： - 多副本。 - Request Load Balancer。 - Replica 负载均衡。 -
每副本 KV Cache。 - Prefill / Decode 负载分布。

实验： - DP=2、DP=4。 - 固定总请求数和请求长度。 -
比较总吞吐、P99、每副本 GPU 利用率。 -
不要将单副本吞吐和多副本总吞吐混为一谈。

## 4.6 EP 实验

MoE 数据流：

``` text
Hidden States
   |
Router / Top-K
   |
Token Permutation
   |
Dispatch
   |
All-to-All
   |
Expert Grouping
   |
Grouped GEMM
   |
Activation
   |
Grouped GEMM
   |
Combine
   |
Output Hidden States
```

重点指标： - Router Latency - Dispatch Latency - All-to-All Latency -
Expert GEMM Latency - Combine Latency - Effective Communication
Bandwidth - Padding Ratio - Expert Load Imbalance - End-to-End MoE Layer
Latency

实验： - EP=2 / EP=4（后端支持时）。 - Token 数量：128 / 512 / 2048 /
8192。 - 均匀分布与倾斜分布。 - 不同 Top-K（以 Gemma
模型实际配置为准）。 - 不同通信后端。 - 不同 Buffer / Message Size。

## 4.7 混合并行

重点比较： - TP4。 - TP2+PP2。 - TP2+DP2+EP4。 - EP4。 - 2P2D。

每种配置记录： - 每卡权重。 - 每卡 KV Cache。 - 每卡 Workspace。 -
通信组。 - Rank Mapping。 - TTFT / TPOT / Throughput。 - 通信延迟。 -
GPU 利用率。

------------------------------------------------------------------------

# 5. KV Cache 与 Hybrid Attention

## 5.1 传统 KV Cache

单层 KV Cache 理论估算：

`M_KV = 2 × L × B × S × H_kv × D_head × bytes`

其中： - L：层数 - B：并发 Batch - S：上下文长度 - H_kv：KV Heads -
D_head：Head Dimension - 2：K 和 V - bytes：每元素字节数

研究： - Paged KV Cache。 - Block Table。 - Block Allocation / Free。 -
Prefix Cache。 - Ref Count。 - Preemption。 - KV Dtype。 - TP 下 KV Head
分布。

## 5.2 Gemma 4 Hybrid KV Cache

Gemma 4 包含 Sliding Window 与 Global Attention： - Sliding Window
层只关注有限窗口历史。 - Global Attention 层需要更长范围历史。 - 不同
Attention Group 的缓存需求可能不同。 - KV Cache
不能简单按所有层相同长度估算。

需要分别统计： - Global Attention 层数量。 - Sliding Window 层数量。 -
每类 KV Heads / Head Dim。 - 每类 Cache Block。 - 每 Token Cache
Bytes。 - 不同 Context Length 的 Cache 容量。 - 每 GPU 分片情况。

## 5.3 KV Cache 源码入口

以当前 vLLM 版本为准，建议定位： - `vllm/v1/core/kv_cache_manager.py` -
`vllm/v1/core/kv_cache_utils.py` -
`vllm/v1/core/single_type_kv_cache_manager.py` -
`vllm/v1/core/kv_cache_coordinator.py` -
`vllm/v1/worker/gpu_model_runner.py` - `vllm/v1/attention/` -
`vllm/distributed/kv_transfer/`

## 5.4 必做实验

  实验              变量                         观察指标
  ----------------- ---------------------------- ---------------------------
  Block Size        16/32/64/128（先确认支持）   内部浪费、分配开销
  Prefix Cache      On/Off                       命中率、TTFT
  Chunked Prefill   Chunk Size                   Prefill 吞吐、Decode TPOT
  KV Dtype          BF16 / 后端支持的低精度      显存、数值、性能
  Hybrid Cache      Window / Global              Cache 占用
  TP KV             TP2 / TP4                    每卡 Cache
  KV Transfer       本地 / 跨实例                传输时间、带宽

交付： - KV Cache 显存估算器。 - Hybrid Cache 分析报告。 - Prefix Cache
实验。 - Chunked Prefill 实验。

学习链接： -
https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/ -
https://docs.vllm.ai/en/stable/design/prefix_caching/ -
https://docs.vllm.ai/en/stable/api/vllm/v1/core/kv_cache_manager/ -
https://arxiv.org/abs/2309.06180

------------------------------------------------------------------------

# 6. Attention 算法与变体

## 6.1 区分算法机制和加速实现

  类型                 含义                代表
  -------------------- ------------------- ---------------------
  Full Attention       完整历史 QK 计算    标准 Attention
  FlashAttention       IO-aware 高效实现   FlashAttention
  PagedAttention       KV Cache 分页管理   vLLM PagedAttention
  Sliding Window       局部历史范围        Gemma 4
  MLA                  Latent KV 压缩      DeepSeek-V2
  Linear / Recurrent   递归状态更新        Gated DeltaNet
  Sparse Attention     选择性访问历史      DSA
  Hybrid Attention     多种机制组合        Gemma / Qwen

## 6.2 建议学习顺序

1.  Full Attention：QKᵀ、Scale、Mask、Softmax、PV。
2.  FlashAttention：Online Softmax、Tiling、IO Complexity。
3.  PagedAttention：Block Table、KV Block Mapping。
4.  Sliding Window：局部 KV 访问。
5.  MLA：Latent Cache。
6.  Gated DeltaNet：Recurrent State。
7.  DSA：Indexer、Top-K、Sparse KV Gather。

## 6.3 模型与算子对应

  模型              重点
  ----------------- ----------------------------------------
  Gemma 4 31B       Sliding Window + Global Attention
  Gemma 4 26B-A4B   Hybrid Attention + MoE
  Qwen3.5           Gated DeltaNet + Gated Attention + MoE
  DeepSeek-V3.2     DSA / Indexer / Sparse Attention

## 6.4 必须掌握的问题

-   Full Attention 的计算复杂度。
-   Prefill 与 Decode 的计算差异。
-   FlashAttention 为什么减少 HBM 访问。
-   PagedAttention 与 FlashAttention 的关系。
-   Sliding Window 如何减少 KV 访问。
-   MLA 如何减少 Cache。
-   GDN 如何维护 Recurrent State。
-   DSA Indexer 如何选取 KV Block。
-   Sparse Gather 为什么容易成为访存瓶颈。
-   Hybrid Attention 如何影响 Scheduler 和 KV Cache。

论文链接： - FlashAttention：https://arxiv.org/abs/2205.14135 -
FlashAttention-2：https://arxiv.org/abs/2307.08691 -
PagedAttention：https://arxiv.org/abs/2309.06180 - DeepSeek-V2 /
MLA：https://arxiv.org/abs/2405.04434 - Gated
DeltaNet：https://arxiv.org/abs/2412.06464 -
DeepSeek-V3.2：https://arxiv.org/abs/2512.02556

------------------------------------------------------------------------

# 7. GPU Kernel 优化与 Profiling

## 7.1 性能分析原则

不能只报告相对 PyTorch 的加速比。算子性能比较采用： - OneFlow
参考实现（如果对应算子语义、精度和 Shape 一致）。 - 当前 MACA
原始实现。 - 优化后的 TileLang / Triton Kernel。 -
推理引擎原始版本与修改版本。

每个算子记录： - Correctness / Numerical Error - Latency - FLOPs - HBM
Bytes - Arithmetic Intensity - MFU - MBU - Registers per Thread - Shared
Memory per Block - Occupancy - Spill / Local Memory - Instruction
Count - Stall / Wait Reasons

## 7.2 MFU / MBU

MFU：

`MFU = (Actual FLOPs / Execution Time) / Peak Compute Throughput`

MBU：

`MBU = (Actual HBM Bytes / Execution Time) / Peak HBM Bandwidth`

Arithmetic Intensity：

`AI = FLOPs / Actual HBM Bytes`

注意： - MFU 的 FLOPs 口径必须统一。 - MBU 应尽量使用硬件计数器测量实际
HBM 流量。 - 不能用 Tensor 输入输出大小直接代替 HBM Bytes。 - Cache
命中会让逻辑访存与 HBM 流量不同。 - All-to-All
应另外计算通信有效带宽，不能混入 HBM MBU。

## 7.3 算子与指标

  算子               常见瓶颈           重点指标
  ------------------ ------------------ ------------------------
  GEMM               计算受限           MFU、矩阵单元利用率
  Grouped GEMM       计算与负载不均衡   MFU、SM 利用率
  RMSNorm            访存 / Reduction   MBU、向量化、寄存器
  RoPE               访存与计算混合     MBU、指令效率
  KV Gather          随机访存           MBU、Memory Stall
  Sparse Attention   索引、访存、计算   MFU、MBU、Gather 开销
  All-to-All         通信               有效通信带宽、Latency
  GDN Decode         状态更新与访存     MBU、Register、Latency

## 7.4 推荐研究的 Kernel

### A. Grouped GEMM

-   BLOCK_M / BLOCK_N / BLOCK_K
-   Warp 数量
-   MMA / 矩阵计算指令
-   Shared Memory Layout
-   Double Buffer
-   Register Fragment
-   Occupancy
-   不同 Expert M 分布

### B. RMSNorm

-   Reduction
-   Warp Shuffle
-   Shared Memory
-   Vectorized Load / Store
-   Register Caching
-   Fusion
-   MBU

### C. GDN Decode（扩展）

-   Recurrent State
-   Conv State
-   Gate
-   State Update
-   Prefill Chunking
-   Decode Kernel Fusion

### D. Flash / Sparse Attention（扩展）

-   Tiling
-   Online Softmax
-   KV Cache Layout
-   Sparse Block Indexing
-   Gather
-   Shared Memory Layout

## 7.5 寄存器与 Occupancy

需要分析： - Register Allocation。 - Register Pressure。 - Register
Spill。 - Live Range。 - Occupancy。 - Instruction-Level Parallelism。 -
Warp Scheduling。

实验表：

  -------------------------------------------------------------------------------------
     BLOCK_M    BLOCK_N    BLOCK_K   Registers/thread   Occupancy      Spill    Latency
  ---------- ---------- ---------- ------------------ ----------- ---------- ----------
          32         64         32               实测        实测       实测       实测

          64         64         32               实测        实测       实测       实测

          64        128         32               实测        实测       实测       实测

         128        128         64               实测        实测       实测       实测
  -------------------------------------------------------------------------------------

Occupancy 不是越高越好，需要结合寄存器、ILP、访存等待和整体 Latency
判断。

## 7.6 Bank Conflict、WMMA、Swizzle 与内联汇编

必须理解： 1. 矩阵计算 API 不保证所有 Shared Memory 访问无 Bank
Conflict。 2. Bank Conflict 来自线程访问映射到同一 Bank。 3.
Padding、Swizzle、Layout Transform 能改变访问映射。 4. NVIDIA TMA 的
Swizzle 是特定硬件能力，不应直接假定 MACA 有相同 API 或行为。 5. C500 的
MACA 异步拷贝与 NVIDIA TMA 不能直接等同。 6. PTX 是 NVIDIA 指令集；C500
应分析 MACA 编译器输出的目标指令 / ISA。PTX 文档可作为 NVIDIA
体系的学习参考，不应当作 C500 汇编文档。

建议实验： - 普通 Shared Memory Layout。 - Padding Layout。 - Swizzle
Layout（后端支持时）。 - 不同 MMA 数据布局。 - Async Copy + Double
Buffer（后端支持时）。

比较： - Bank Conflict。 - Shared Memory Throughput。 - Register
Usage。 - Occupancy。 - Spill。 - Kernel Latency。

## 7.7 Profiling 工具

C500 优先使用 MACA 对应工具： -
mcProfiler：计算、访存、调度、Roofline、硬件资源指标。 - Cycle
Trace：指令执行周期、流水线等待、访存等待。 - McTrace / MCPTI：多
Stream、Kernel Launch、Memcpy、同步时间线。 -
编译器资源报告：寄存器、Shared Memory、Spill。 - MACA 目标 ISA /
反汇编工具：指令分析。 - Kineto / PyTorch
Profiler：推理调用链与算子时间。

NCU 是 NVIDIA Nsight Compute，不是 C500 原生 Profiling
工具。可以学习它的分析方法，但不能直接把 NCU 作为 C500 的实际分析工具。

## 7.8 OneFlow 参考实现

建议每个算子目录统一：

``` text
operator/
├── reference_oneflow.py
├── baseline_maca.py
├── optimized_tilelang.py
├── test_correctness.py
├── benchmark.py
├── profiler.py
└── README.md
```

所有对比统一
Shape、Dtype、Layout、Semantics、Warmup、Repetition、Synchronization 和
Correctness Tolerance。

不要只写相对 PyTorch 的性能数字。

学习链接： - https://github.com/MetaX-MACA/mcoplib -
https://github.com/MetaX-MACA/tilelang-metax -
https://github.com/MetaX-MACA/TileOPs-Metax -
https://github.com/tile-ai/tilelang - https://triton-lang.org/ -
https://developer.metax-tech.com/

------------------------------------------------------------------------

# 8. MoE 通信与性能优化

## 8.1 完整执行链路

``` text
Hidden States
    |
  Router
    |
  Top-K
    |
Token Permutation
    |
  Dispatch
    |
 All-to-All
    |
Expert Grouping
    |
Grouped GEMM
    |
Activation
    |
Grouped GEMM
    |
  Combine
    |
Output Hidden States
```

## 8.2 通信后端候选

在当前 MACA 环境中核对是否可用： - MCCL Collective。 - AG/RS。 -
MxMesh。 - DeepEP High Throughput。 - DeepEP Low Latency。

不要只根据仓库名字判断兼容性，先运行官方测试和当前版本示例。

## 8.3 实验设计

变量： - GPU 数：2 / 4。 - Token 数：128 / 512 / 2048 / 8192。 - Token
分布：均匀 / 倾斜 / 极端热点。 - Top-K：按 Gemma 实际模型配置。 -
Message Size：4KB / 64KB / 1MB / 16MB / 64MB（通信 microbenchmark）。 -
Dtype：BF16 / FP16 / FP32 / INT32（后端支持时）。

指标： - Dispatch / Combine Latency。 - All-to-All Effective
Bandwidth。 - Padding Ratio。 - Expert Load Imbalance。 - Grouped GEMM
MFU。 - End-to-End MoE Layer Latency。

## 8.4 通信计算重叠

研究： - Communication Stream。 - Compute Stream。 - Event
Dependency。 - Double Buffer。 - Chunked Dispatch。 - Expert GEMM
分块执行。

目标不是简单增加
Stream，而是验证通信与计算的时间线是否真正重叠，以及是否降低了完整 MoE
Layer 的关键路径时间。

## 8.5 官方 MoE Baseline 盘点与优化切入点

先把官方实现作为不可随意修改的 Baseline，完成复现、Profiling 和优化验证。

官方代码入口：
- vLLM-MetaX：https://github.com/MetaX-MACA/vLLM-metax
- mcoplib：https://github.com/MetaX-MACA/mcoplib
- TileOPs-Metax：https://github.com/MetaX-MACA/TileOPs-Metax
- DeepEP：https://github.com/deepseek-ai/DeepEP

建议按以下顺序开展：

1. 在当前官方 vLLM-MetaX 版本中定位 Gemma 4 26B-A4B 的 MoE 执行路径。
2. 找到 Router、Top-K、Token Permutation、Dispatch、All-to-All、Expert GEMM 和 Combine 的实际调用链。
3. 确认每个阶段使用的官方 Kernel / 通信后端，记录版本、配置和 Shape。
4. 使用 mcProfiler / Trace 对各阶段进行分段 Profiling。
5. 先判断瓶颈属于通信、专家负载不均衡、Grouped GEMM、Buffer 管理还是同步等待。
6. 只对有数据证明的瓶颈开展优化，并与未修改的官方实现进行相同条件对照。

优化候选：
- 不均匀 Token 分布下的 Dispatch / Combine 开销。
- 不同 Token 数量下的 All-to-All 后端选择。
- Grouped GEMM 的专家负载与 Tile 配置。
- 通信与 Expert GEMM 的重叠程度。
- 临时 Buffer、Padding 和数据布局开销。

**阶段交付物：** 官方 MoE 调用链、分阶段延迟表、通信后端对比、Profiler 原始数据和优化实验报告。

------------------------------------------------------------------------

# 9. PD 分离与 NIXL

## 9.1 2P2D 资源布局

``` text
Prefill Instance (TP=2)       Decode Instance (TP=2)
GPU0 + GPU1                   GPU2 + GPU3
       |                            ^
       |       KV Transfer          |
       +------ NIXL / Connector ----+
```

每个 P/D 实例都需要自己的模型权重分片，不能只计算一份模型权重。

## 9.2 研究内容

-   Prefill 生成 KV。
-   Connector 生成传输元数据。
-   NIXL 传输 KV。
-   Decode 侧映射远端 KV Block。
-   Scheduler 根据传输完成状态继续执行。
-   请求取消、超时、失败与资源回收。

研究对象： - KV Block IDs。 - Remote Block IDs。 - Engine / Request
IDs。 - Transfer Metadata。 - Buffer Registration。 - P2P / RDMA
路径（实际支持情况需确认）。 - Async Transfer。 - Completion Event。

## 9.3 实验矩阵

  参数          候选值
  ------------- ---------------------------------------------------------
  P/D 配置      2P2D；其他比例作为扩展
  Prompt        512 / 2K / 8K / 32K
  Output        128 / 512 / 1K
  Concurrency   1 / 4 / 16 / 32
  指标          TTFT / TPOT / P99 ITL / KV Transfer Latency / Bandwidth

必须验证 Decode 确实使用 Prefill 传来的 KV，而不是重新计算 Prompt。

## 9.4 参考资源

-   https://docs.vllm.ai/en/latest/features/disagg_prefill/
-   https://docs.vllm.ai/en/latest/features/nixl_connector_usage/
-   https://github.com/MetaX-MACA/vLLM-metax/pull/381
-   https://github.com/ai-dynamo/nixl
-   https://github.com/ai-dynamo/mooncake

------------------------------------------------------------------------

# 10. Attention / FFN（A/F）分离

A/F 分离和 PD 分离不是同一个维度。

  维度       PD                      A/F
  ---------- ----------------------- ----------------------------
  切分对象   Prefill / Decode 阶段   Attention / FFN 模块
  传输数据   KV Cache                Hidden States / Activation
  主要目标   TTFT / TPOT 资源隔离    计算资源池化
  调度粒度   请求、阶段              层、Token、计算模块

## 10.1 静态 PoC

``` text
Attention Pool (GPU0, GPU1)
          |
   Hidden States Transfer
          |
FFN / MoE Pool (GPU2, GPU3)
          |
  Router / Expert Dispatch
          |
      Expert GEMM
          |
        Combine
          |
   Return Activation
```

## 10.2 需要研究的问题

1.  Attention 输出 Hidden States 的 Shape / Dtype / Layout。
2.  A 侧 TP Shard 如何映射到 F 侧。
3.  Hidden States 传输使用何种 MCCL / P2P 路径。
4.  Router 放在 A 侧还是 F 侧。
5.  Expert IDs 与 Token Index 如何传递。
6.  F 侧 EP 如何分组。
7.  Combine 后如何返回 A 侧。
8.  跨组通信和同步成本。
9.  是否能与计算重叠。
10. 分离后是否真的降低端到端时间。

传输量粗略估算：

`Bytes = Batch × Tokens × HiddenSize × BytesPerElement`

实际传输还可能包含路由元数据、对齐和额外 Buffer。

## 10.3 验收标准

-   2+2 GPU 静态分配。
-   A 侧执行 Attention 或生成等价 Hidden States。
-   跨 GPU 传输。
-   F 侧执行 FFN / Expert GEMM。
-   返回结果。
-   与未分离参考路径做数值校验。
-   统计传输、计算、同步耗时。
-   形成是否值得分离的性能结论。

第一版只做 PoC，不要求完整接入 vLLM。

------------------------------------------------------------------------

# 11. Scheduler、Continuous Batching 与 Graph

## 11.1 源码入口

-   `vllm/v1/core/sched/scheduler.py`
-   `vllm/v1/engine/`
-   `vllm/v1/worker/gpu_model_runner.py`
-   `vllm/v1/core/kv_cache_manager.py`

## 11.2 研究内容

  机制                   问题
  ---------------------- --------------------------------
  Continuous Batching    请求如何动态进入和离开 Batch？
  Chunked Prefill        为什么拆分 Prompt？
  Preemption             KV Cache 不够时如何处理？
  Prefix Cache           相同前缀如何复用？
  Async Scheduling       CPU 调度和 GPU 执行如何重叠？
  Graph Capture          如何减少 Launch 开销？
  Speculative Decoding   如何减少 Decode 步数？

## 11.3 Eager / Graph 实验

在 C500 上使用当前 MACA / PyTorch 兼容环境实际支持的 Graph
API，不直接假设 NVIDIA CUDA Graph 的所有硬件行为一致。

比较： - Eager。 - Graph Capture。 - Graph Replay。 - Graph + Continuous
Batching。 - Graph + TP。

记录： - CPU Launch Overhead。 - GPU Kernel Time。 - Capture Memory。 -
Replay Latency。 - TPOT。 - P99 ITL。

------------------------------------------------------------------------

# 12. GPU Topology 与 NUMA

## 12.1 采集

``` bash
mx-smi topo -n
numactl -H
lscpu
lspci -tv
```

记录： - GPU-GPU Link。 - GPU / NUMA Affinity。 - PCIe Root Complex。 -
CPU Affinity。 - P2P 可用性。 - 不同 Rank Mapping 的通信延迟。

## 12.2 Rank Mapping 实验

候选： - 默认 GPU 顺序。 - 交错 Rank。 - 按实际拓扑分组。

比较： - AllReduce。 - AllGather。 - All-to-All。 - P2P Bandwidth。 -
End-to-End TPOT。

不要通过改变 `CUDA_VISIBLE_DEVICES` 就宣称修改了硬件拓扑。Rank
Mapping、CPU Affinity、NUMA Binding 和 GPU P2P 是不同层次。

------------------------------------------------------------------------

# 13. Benchmark 规范与结果管理

## 13.1 Serving Benchmark

固定： - Model Revision。 - Dtype / Quantization。 - Input Length。 -
Output Length。 - Concurrency。 - Sampling Parameters。 - Warmup。 -
Repetition。 - Synchronization。 - 软件版本和 Git Commit。

指标： - TTFT。 - TPOT。 - ITL。 - P50 / P95 / P99。 - Request
Throughput。 - Output Tokens/s。 - GPU Memory。 - KV Cache Utilization。

## 13.2 Kernel Benchmark

记录： - Correctness。 - Latency。 - FLOPs。 - HBM Bytes。 - MFU。 -
MBU。 - Arithmetic Intensity。 - Register Usage。 - Shared Memory。 -
Occupancy。 - Spill。 - Instruction Count。 - Stall Reasons。

## 13.3 通信 Benchmark

记录： - Collective Type。 - Message Size。 - Rank Count。 - Dtype。 -
Latency。 - Effective Bandwidth。 - Synchronization Cost。 -
Topology。 - Rank Mapping。

## 13.4 实验配置样例

``` yaml
hardware:
  gpu: MetaX-C500
  gpu_count: 4

software:
  maca_sdk: record_actual_version
  torch: record_actual_version
  vllm_metax_commit: record_actual_commit

model:
  name: google/gemma-4-26B-A4B
  revision: record_actual_revision
  dtype: bfloat16

parallel:
  tp: 1
  pp: 1
  dp: 4
  ep: 4

workload:
  input_length: 2048
  output_length: 512
  concurrency: 16

metrics:
  - ttft
  - tpot
  - p99_itl
  - throughput
  - gpu_memory
  - all_to_all_latency
```

注意该 YAML 是配置记录格式示例，不代表上述并行组合当前必然受支持。

## 13.5 实验目录

``` text
results/
├── raw/
├── processed/
├── figures/
├── profiler/
└── reports/
```

每次实验保留： - JSON / YAML 配置。 - 原始 Benchmark 输出。 - Profiler
原始结果。 - 设备拓扑。 - Git Commit。 - Docker Image Tag。 - 分析图表。

------------------------------------------------------------------------

# 14. 官方 Baseline 清单与优化验证流程

本项目当前阶段聚焦官方实现复现、性能分析和定向优化，不安排 PR 认领或上游贡献任务。官方仓库作为代码来源、实现参考和性能对照基线。

## 14.1 三层 Baseline 体系

| 层次 | 官方来源 | 用途 | 对比目标 |
|---|---|---|---|
| 推理系统 | vLLM-MetaX 官方发布版本 / 镜像 | Gemma 4 serving、TP/PP/DP/EP、KV Cache、PD | 未修改官方版本 vs 自己的系统优化版本 |
| GPU 算子 | mcoplib 官方 Kernel | C500 上已有优化算子的性能与硬件利用率 | mcoplib vs 自己的 TileLang / Triton 实现 |
| 数值参考与算子规范 | OneFlow Reference、TileOPs-Metax Spec / Tests | 数值正确性、计算语义、输入输出约束 | Reference vs 官方 Kernel vs 优化 Kernel（可用时） |

不要把三个层次混为一谈：OneFlow 是适用算子的参考实现；mcoplib 是 C500 官方优化 Kernel 基线；vLLM-MetaX 是完整推理系统基线。

## 14.2 版本冻结

每次正式实验必须记录：
- vLLM-MetaX Git Commit / Release Tag。
- 官方 Docker Image Tag 和 Digest。
- MACA SDK / Driver 版本。
- PyTorch、MCCL、mcoplib、TileLang 版本。
- 模型 Revision、Dtype、量化配置。
- GPU 拓扑、Rank Mapping、NUMA Affinity。
- 启动参数、环境变量和 Kernel 配置。

建议保留两个 Git 工作区或分支：
- `baseline`：官方代码，不做任何修改，只用于复现原始结果。
- `experiment`：基于同一 Commit 的实验修改，用于验证优化。

如果升级官方版本，建立新的 Baseline 版本，不要把不同软件版本的结果直接放在同一张性能对比图中。

## 14.3 Baseline Inventory

| 对象 | 需要确认的官方实现 | 必须记录的内容 |
|---|---|---|
| Gemma 4 31B | 官方模型适配、Attention Backend、TP/PP | 启动成功情况、每卡显存、TTFT、TPOT、吞吐 |
| Gemma 4 26B-A4B | 官方 MoE、Router、EP、通信后端 | EP 支持情况、Dispatch / Combine、专家负载 |
| Grouped GEMM | mcoplib 对应 Kernel | 支持 Shape、Dtype、Layout、Latency、MFU |
| RMSNorm | mcoplib 对应 Kernel | 支持 Shape、Latency、MBU、Register |
| Attention | 当前 Gemma 4 实际使用的官方 Backend | Prefill / Decode Shape、Latency、KV Layout |
| MCCL / MxMesh / DeepEP | 当前镜像中实际可用的后端 | 初始化方式、支持拓扑、通信延迟和带宽 |
| NIXL Connector | 当前 vLLM-MetaX 的 P/D 实现 | 传输模式、KV 格式、支持配置、真实传输验证 |
| mcProfiler | C500 对应 Profiling 工具 | 指标可用性、Roofline、Cycle Trace、资源报告 |

## 14.4 每个优化课题的标准流程

1. **Official Source**：定位官方调用入口和具体实现文件。
2. **Reproduce**：在冻结环境中复现官方测试或 Benchmark。
3. **Correctness**：建立参考结果，确认 Shape、Dtype、Layout、数值容差和计算语义。
4. **Measure**：记录 Latency、吞吐、显存、通信时间及硬件指标。
5. **Profile**：用 mcProfiler、Cycle Trace、编译器资源报告定位瓶颈。
6. **Hypothesis**：提出一个可以被实验验证的优化假设。
7. **Optimize**：只改动与假设相关的代码，避免一次改变多个变量。
8. **Compare**：与同一官方 Baseline、同一硬件和同一工作负载对照。
9. **End-to-End**：验证 Kernel 或通信优化是否真正改善模型推理。
10. **Document**：保留配置、原始数据、Profiler 文件、分析过程和结论。

## 14.5 性能比较规则

- 算子性能优先比较 OneFlow Reference（可运行且语义一致时）、mcoplib 官方 Kernel 和自己的优化 Kernel。
- 系统性能比较未修改的官方 vLLM-MetaX 与实验修改版本。
- 通信性能比较当前官方可用后端，固定 Rank 数、Message Size、Dtype 和拓扑。
- 不使用 NVIDIA GPU 上的性能数字作为 C500 的直接 Baseline。
- 不以“相对 PyTorch 加速多少倍”作为唯一性能结论。
- 每个结果都要同时给出绝对延迟、测试 Shape、Dtype、硬件配置和测量方法。
- 若官方实现已经接近硬件上限，应记录“没有明确优化空间”，而不是强行制造加速结果。

**本章验收：** 建立一份官方实现清单、版本锁定文件、Baseline 原始结果目录和每个候选优化点的 Profiling 报告。

------------------------------------------------------------------------

# 15. 16 周详细执行路线

## 阶段 0：硬件与软件环境（第 1 周）

任务： - C500 拓扑和 NUMA。 - MACA / Driver / PyTorch / vLLM-MetaX
版本锁定。 - mcProfiler / Cycle Trace 可用性。 - Gemma 4 31B
加载验证。 - Gemma 4 26B-A4B 加载验证。 - TP=2 / TP=4 基础启动。

交付： - Hardware Profile。 - Software Manifest。 - 模型支持矩阵。 -
基础启动脚本。

验收： - 四张卡可见。 - Dense / MoE 至少各一个模型成功加载。 -
记录实际每卡显存。 - 记录可用通信后端。

## 阶段 1：推理引擎架构（第 2～3 周）

任务： - API Server。 - EngineCore。 - Scheduler。 - ModelRunner。 -
Worker。 - KV Cache Manager。 - Attention Backend。 - Distributed
Process Group。

交付： - 请求执行流程图。 - 关键源码阅读笔记。 -
一次真实请求的调用链分析。

验收： - 能从请求入口追踪到 GPU Kernel。 - 能解释请求调度和 KV Cache
生命周期。

## 阶段 2：KV Cache / Hybrid Attention（第 4～5 周）

任务： - Block Allocation。 - Prefix Cache。 - Chunked Prefill。 - Gemma
Hybrid Attention。 - Cache Group。 - 显存估算器。 - Eager / Graph 对比。

交付： - KV Cache Estimator。 - Prefix Cache 报告。 - Hybrid KV Cache
报告。 - Graph 对比报告。

验收： - 理论与实际显存有对照。 - 有固定请求集的性能数据。 - 能解释不同
Attention 层的缓存差异。

## 阶段 3：Kernel Profiling（第 6～8 周）

任务： - OneFlow 参考实现。 - Grouped GEMM。 - RMSNorm。 -
GDN（扩展）。 - TileLang。 - MFU / MBU。 - Register / Occupancy /
Spill。 - MACA ISA / 指令分析。 - Shared Memory Layout。

交付： - 一个计算受限 Kernel Case Study。 - 一个访存受限 Kernel Case
Study。 - Profiler 数据与优化前后对比。

验收： - 正确性通过。 - 能解释瓶颈。 - 有硬件指标，而不只是 Python
计时。 - 有推理端到端收益验证（适用时）。

## 阶段 4：TP / PP / DP / EP（第 9～11 周）

任务： - TP2 / TP4。 - PP2 / PP4。 - TP2+PP2。 - DP2 /
DP4（容量允许时）。 - EP4。 - TP2+DP2+EP4（后端支持时）。 - AllReduce /
All-to-All。 - Token Skew。 - 通信计算重叠。 - Topology Mapping。

交付： - 并行策略对比报告。 - MoE 通信分解报告。 -
一份通信性能分解报告和明确的优化假设。

验收： - 有各配置真实启动记录。 - 有吞吐、延迟、显存、通信分解数据。 -
能解释不同并行方式的适用场景。

## 阶段 5：PD 分离（第 12～13 周）

任务： - NIXL。 - KV Connector。 - 2P2D。 - KV Transfer。 -
请求生命周期。 - 传输失败和资源回收。

交付： - 2P2D Demo。 - KV Transfer 报告。

验收： - Decode 真实读取 Prefill 传来的 KV。 - 数值或输出正确。 -
有传输延迟和有效带宽。 - 有单实例与 PD 对照。

## 阶段 6：A/F 分离 PoC（第 14～15 周）

任务： - 2+2 GPU 静态分配。 - Hidden States Transfer。 - F 侧 Expert
GEMM。 - Expert Routing。 - 返回 Activation。 - Topology-aware Mapping。

交付： - A/F PoC。 - 架构设计图。 - 通信与计算时间分解。

验收： - 端到端数值正确。 - 能测量传输开销。 - 能说明分离是否值得。

## 阶段 7：整合与优化结论（第 16 周）

任务： - Benchmark 自动化。 - README。 - 实验报告。 - 官方 Baseline 与优化版本对照。 - 性能图表。 - 简历项目描述。

交付： - MetaX-InferLab 仓库。 - 完整的 Baseline Inventory。 - Kernel 优化专题。 - 分布式推理专题。 - 技术报告。

------------------------------------------------------------------------

# 16. 建议仓库目录

``` text
MetaX-InferLab/
├── README.md
├── configs/
│   ├── hardware/
│   ├── models/
│   ├── parallel/
│   │   ├── tp/
│   │   ├── pp/
│   │   ├── dp/
│   │   └── ep/
│   └── pd/
├── benchmarks/
│   ├── serving/
│   ├── communication/
│   ├── attention/
│   ├── moe/
│   ├── kv_cache/
│   └── graph/
├── kernels/
│   ├── gemm/
│   ├── grouped_gemm/
│   ├── rmsnorm/
│   ├── gdn/
│   ├── attention/
│   └── sparse_attention/
├── distributed/
│   ├── tp/
│   ├── pp/
│   ├── dp/
│   ├── ep/
│   ├── pd/
│   └── af/
├── tools/
│   ├── topology/
│   ├── profiler/
│   ├── kv_estimator/
│   ├── trace_analyzer/
│   └── report_generator/
├── tests/
│   ├── correctness/
│   ├── kernels/
│   ├── distributed/
│   └── integration/
├── results/
│   ├── raw/
│   ├── processed/
│   ├── figures/
│   └── reports/
└── docs/
    ├── 01_hardware.md
    ├── 02_vllm_architecture.md
    ├── 03_kv_cache.md
    ├── 04_attention.md
    ├── 05_kernel_optimization.md
    ├── 06_parallelism.md
    ├── 07_moe.md
    ├── 08_pd_disaggregation.md
    ├── 09_af_disaggregation.md
    └── 10_performance_analysis.md
```

------------------------------------------------------------------------

# 17. 面试知识点与项目验证清单

## 推理引擎

-   [ ] vLLM 请求执行链路。
-   [ ] Scheduler。
-   [ ] Continuous Batching。
-   [ ] Chunked Prefill。
-   [ ] Preemption。
-   [ ] ModelRunner。
-   [ ] Worker。
-   [ ] Attention Backend。

## KV Cache

-   [ ] PagedAttention。
-   [ ] Block Table。
-   [ ] Prefix Cache。
-   [ ] Hybrid KV Cache。
-   [ ] Sliding Window Cache。
-   [ ] MLA Cache。
-   [ ] Recurrent State。
-   [ ] KV Transfer。

## GPU Kernel

-   [ ] FLOPs 计算。
-   [ ] Arithmetic Intensity。
-   [ ] Roofline。
-   [ ] MFU / MBU。
-   [ ] Register Allocation。
-   [ ] Register Spill。
-   [ ] Occupancy。
-   [ ] Shared Memory Bank Conflict。
-   [ ] Padding / Swizzle。
-   [ ] Warp / Thread Mapping。
-   [ ] Async Copy。
-   [ ] Double Buffer。
-   [ ] MMA / ISA。

## 分布式推理

-   [ ] TP。
-   [ ] PP。
-   [ ] DP。
-   [ ] EP。
-   [ ] CP。
-   [ ] AllReduce。
-   [ ] AllGather。
-   [ ] ReduceScatter。
-   [ ] All-to-All。
-   [ ] Communication / Compute Overlap。
-   [ ] GPU Topology。
-   [ ] NUMA。
-   [ ] Rank Mapping。

## 高级推理架构

-   [ ] PD Disaggregation。
-   [ ] NIXL。
-   [ ] KV Connector。
-   [ ] A/F Disaggregation。
-   [ ] Hidden States Transfer。
-   [ ] Expert Routing。
-   [ ] MTP / Speculative Decoding。
-   [ ] Graph Capture / Replay。

------------------------------------------------------------------------

# 18. 最终验收标准

  成果               验收标准
  ------------------ ----------------------------------------
  硬件基线           4 卡拓扑、NUMA、软件版本完整记录
  Dense 推理         Gemma 4 31B TP2 / TP4 可复现
  MoE 推理           Gemma 4 26B-A4B EP4 或明确记录后端限制
  KV Cache           显存估算与实际分配对照
  Hybrid Attention   Sliding Window / Global Cache 分析
  Kernel             两个深度 Case Study，含硬件指标
  通信               AllReduce / All-to-All Benchmark
  并行策略           TP / PP / DP / EP 对比
  PD                 真实 KV Transfer 验证
  A/F                静态跨 GPU PoC
  基线与优化验证     官方实现复现、Profiling、优化前后对照
  文档               架构、实验、Profiling、性能报告

## 18.1 最终建议准备的 10 张图

1.  C500 GPU Topology / NUMA 图。
2.  vLLM 请求执行链路图。
3.  Gemma 4 Dense / MoE 架构图。
4.  Hybrid KV Cache 生命周期图。
5.  TP / PP / DP / EP 并行拓扑图。
6.  MoE Dispatch / Combine 数据流图。
7.  GEMM Roofline 图。
8.  Register / Occupancy / Memory Profiling 图。
9.  PD 分离 KV Transfer 时序图。
10. A/F 分离路由和 Hidden States 传输图。

------------------------------------------------------------------------

# 19. 推荐学习资料总表

## 推理引擎

-   vLLM：https://github.com/vllm-project/vllm
-   vLLM Docs：https://docs.vllm.ai/
-   SGLang：https://github.com/sgl-project/sglang

## Gemma 4

-   Gemma 4 Overview：https://gemma.ai/models/gemma-4/
-   Gemma 4 31B：https://huggingface.co/google/gemma-4-31B
-   Gemma 4 26B-A4B：https://huggingface.co/google/gemma-4-26B-A4B
-   Gemma 4 Technical Report：https://arxiv.org/abs/2607.02770

## MACA / MetaX

-   Developer Community：https://developer.metax-tech.com/
-   vLLM-MetaX：https://github.com/MetaX-MACA/vLLM-metax
-   mcoplib：https://github.com/MetaX-MACA/mcoplib
-   TileOPs-Metax：https://github.com/MetaX-MACA/TileOPs-Metax
-   TileLang-MetaX：https://github.com/MetaX-MACA/tilelang-metax

## Kernel

-   TileLang：https://github.com/tile-ai/tilelang
-   TileLang Docs：https://tilelang.com/
-   Triton：https://triton-lang.org/
-   CUDA Programming Guide（通用 GPU 概念及 NVIDIA
    特性参考）：https://docs.nvidia.com/cuda/cuda-c-programming-guide/
-   PTX ISA（NVIDIA 指令集参考，不是 MACA ISA
    文档）：https://docs.nvidia.com/cuda/parallel-thread-execution/

## 分布式推理

-   DeepEP：https://github.com/deepseek-ai/DeepEP
-   NIXL：https://github.com/ai-dynamo/nixl
-   Mooncake：https://github.com/ai-dynamo/mooncake
-   vLLM
    Parallelism：https://docs.vllm.ai/en/latest/serving/parallelism_scaling/
-   vLLM
    EP：https://docs.vllm.ai/en/stable/serving/expert_parallel_deployment/
-   vLLM PD：https://docs.vllm.ai/en/latest/features/disagg_prefill/

## Attention 论文

-   FlashAttention：https://arxiv.org/abs/2205.14135
-   FlashAttention-2：https://arxiv.org/abs/2307.08691
-   PagedAttention：https://arxiv.org/abs/2309.06180
-   DeepSeek-V2 / MLA：https://arxiv.org/abs/2405.04434
-   Gated DeltaNet：https://arxiv.org/abs/2412.06464
-   DeepSeek-V3.2：https://arxiv.org/abs/2512.02556

------------------------------------------------------------------------

# 20. 简历描述模板（完成后填写真实数据）

## MetaX-InferLab：基于 4×MetaX C500 的高性能分布式推理引擎优化

**技术栈：**
Python、PyTorch、vLLM-MetaX、MACA、MCCL、DeepEP、TileLang、Triton、NIXL

-   **推理引擎与 KV Cache：** 基于 vLLM-MetaX 分析
    Scheduler、ModelRunner 和 KV Cache Manager，研究 Paged KV
    Cache、Prefix Caching、Hybrid KV Cache 及 Chunked
    Prefill，构建模型显存估算与缓存性能分析工具。
-   **GPU Kernel 优化：** 面向 Grouped GEMM、RMSNorm 等推理算子开展
    TileLang / Triton 优化，结合 mcProfiler、Cycle Trace
    和编译器资源报告，分析 MFU、MBU、Register
    Pressure、Occupancy、Shared Memory 访问效率及指令执行瓶颈。
-   **多卡推理与通信优化：** 在 4×MetaX C500 上研究 TP/PP/DP/EP
    及混合并行，分析 MCCL AllReduce、MoE All-to-All、Dispatch / Combine
    通信开销，研究不均匀 Token 分布与通信计算重叠。
-   **分离式推理：** 基于 NIXL / KV Connector 验证 2P2D Prefill-Decode
    分离，研究跨实例 KV Cache 传输；探索 Attention-FFN 分离中的 Hidden
    States 传输、Expert 路由和拓扑感知资源调度。
-   **性能评估与优化验证：** 建立统一 Benchmark，覆盖算子性能、GPU
    硬件利用率、通信带宽、TTFT、TPOT 和端到端吞吐；以官方 vLLM-MetaX、mcoplib
    为 Baseline，结合 OneFlow 参考实现和 Profiling 数据，定位瓶颈并验证优化效果。

> 简历中只保留已经完成并验证的内容。必须补充真实性能数字、测试条件、优化原因和
> 官方 Baseline 版本；不要提前写未经验证的性能提升。

------------------------------------------------------------------------

# 21. 开始执行时的第一批任务

不要立刻启动所有模型和所有并行组合。第一批按以下顺序：

1.  采集 4 张 C500 的拓扑、NUMA 和软件版本。
2.  在当前镜像上验证 Gemma 4 31B Dense 的 TP=2 / TP=4。
3.  验证 Gemma 4 26B-A4B MoE 的 TP=4 / EP=4。
4.  记录两种模型每卡实际权重、KV Cache、Workspace 和剩余显存。
5.  建立统一 Serving Benchmark。
6.  对 Gemma 4 31B 做 TP Scaling。
7.  对 Gemma 4 26B-A4B 做 EP 通信分解。
8.  阅读 KV Cache Manager 和 MoE All-to-All 代码。
9.  选一个算子做 mcProfiler 分析。
10. 根据实测结果选择优化方向，不预先假定一定存在可优化空间。

**最终原则：先用 Gemma 4 31B 建立 Dense 基准，再用 Gemma 4 26B-A4B 深入
MoE。Qwen3.5 和 DeepSeek-V3.2
作为后续扩展，不让模型适配工作挤占核心的推理系统研究时间。**
