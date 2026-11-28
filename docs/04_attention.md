# Gemma 的 512 维 Attention 为什么在 C500 上启动失败

31B 的全局层每头 512 维，滑窗层每头 256 维。原版 Triton 后端启动 31B TP4 时，Graph 初始化阶段的一次 Attention kernel 申请 82,432 B 共享内存，超过该设备报出的 65,536 B 上限。改动前应先找出究竟是哪个形状失败，再确认减小 tile 后算出的数是否仍正确。[原版 TP4 错误摘录](../results/raw/baselines/31b-stock-triton/stderr.excerpt.txt) · [31B 配置](../configs/models/gemma-4-31B-it/config.json)

## 先跟一个位置算一次注意力

以长度 96 的序列为例。Decode 时只处理末尾一个 query，它从缓存中取出需要的 K 和 V。对于位置 `i` 的 query，参考实现先计算每个可见位置的 `score[j] = dot(q[i], k[j]) / sqrt(head_dim)`，再对分数归一化，用权重加权求和对应的 V。全局因果层可见 `j ≤ i`，窗口宽度为 W 的层只取 `i − W < j ≤ i`。一次 Prefill 可以同时处理多个 query，每个位置都用自己的因果掩码。对长度 S 的整段全局 Prefill，分数对的数量随 S² 增长；逐个生成新 token 时，一个新 query 需要比对的历史随 S 增长。窗口层的历史长度上限是 W。[FP32 参考与掩码](../scripts/c500_triton_attention/probe.py)

块表解决“这些 K/V 在显存哪里”。本例把 96 个位置整理为每页 16 或 32 个槽位，块表告诉 kernel 去哪个物理页取值。tile 则决定计算时一次在片上处理多大一块数据，和缓存页的大小可以分别选择。FlashAttention 所用的分块及在线 softmax 会保存归一化所需的局部统计量，减少完整注意力分数矩阵在 HBM 中的读写。[KV 页与混合缓存](03_kv_cache.md) · [FlashAttention 原论文](https://arxiv.org/abs/2205.14135)

## 在小张量上复现

使用 8 个 query 头，BF16，固定种子 31；参考在 CPU 上以 FP32 计算。GQA 中共享同一 KV 头的 query 头读取相同的 K/V。每组均核对完整输出张量，容差为 `atol=0.025, rtol=0.03`。表里的窗口 48 是单元探针的尺寸，正式模型窗口是 1024。

| 每头维度 | KV 头 | Query 数 | KV 块长 | 掩码 | 原版 | 调整后的最大绝对误差 |
| ---: | ---: | ---: | ---: | --- | --- | ---: |
| 256 | 4 | 32 | 16 | 滑窗 48 | 通过 | 0.003891 |
| 512 | 1 | 32 | 16 | 因果 | 共享内存超限 | 0.002766 |
| 512 | 1 | 1 | 16 | 因果 | 共享内存超限 | 0.002064 |
| 512 | 1 | 32 | 32 | 因果 | 共享内存超限 | 0.002766 |

三个失败的小张量用例均报告需要 148,480 B。数值与整模型报错的 82,432 B 来自不同启动形状。调整在每头 512 维、每元素 2 字节时，把 tile 上限限制为 16，同时把流水级数设为 1。两个参数一起变化，本次数据只能评价这组联合设置。[原版探针输出](../results/raw/attention/original.log) · [调整后输出](../results/raw/attention/smaller_tile.log) · [局部覆盖代码](../scripts/c500_triton_attention/prepare.py)

```bash
# 在安装相同 vLLM-MetaX 的 C500 Linux 镜像，仓库根目录执行。
python3 -P scripts/c500_triton_attention/probe.py
python3 -P scripts/c500_triton_attention/prepare.py
PYTHONPATH="$PWD/scripts/c500_triton_attention${PYTHONPATH:+:$PYTHONPATH}" \
  python3 -P scripts/c500_triton_attention/probe.py
```

## 再用真实请求验证

同版镜像显式选用 `FLASH_ATTN` 时，31B TP4 能通过健康检查，算术题回复却未通过。使用调整后的 `TRITON_ATTN`，同模型同精度通过算术和地理问答，也能执行重复压测。因此本仓给出的 31B TP 扩展性数据使用后者。原版在这个形状上无法完成有效推理，实验没有可用于计算 Attention 改动前后加速比的原版延迟。[Flash 后端算术回复](../results/raw/baselines/31b-stock-flash/check_math.json) · [TP4 算术回复](../results/raw/baselines/31b-tp4/smoke.json) · [TP4 地理回复](../results/raw/baselines/31b-tp4/smoke_geography.json) · [服务压测](../results/raw/baselines/31b-tp4/metrics.json)

### 扩展模型该看哪类缓存

DeepSeek-V2 的 MLA 将历史压缩成低维 latent 表示，分析时需要按保存的 latent 和位置编码相关分量核算。Gated DeltaNet 递推更新状态，计算占用时还要考虑状态大小及回滚策略。DeepSeek-V3.2 的稀疏 Attention 先选出需要访问的位置，除了主 Attention，还应分别测索引选择与稀疏读取。这些是扩展研究的阅读入口，本章实测范围为 Gemma 的全局层和滑窗层。[DeepSeek-V2](https://arxiv.org/abs/2405.04434) · [Gated DeltaNet](https://arxiv.org/abs/2412.06464) · [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556)
