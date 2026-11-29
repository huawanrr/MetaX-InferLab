# 4096 个 token 在每张卡上占多少 KV

26B-A4B TP4 的启动日志给出两个数：rank 0 可用 KV 显存 **39.75 GiB**，引擎报告容量 **873,893 token**。以一条长度为 4096 的序列来算，已经算好的有效 K/V 只需 **90 MiB/卡**。下面分别计算有效内容、调度准入上界和整个缓存池，三个量可以各自核对。[启动日志](../results/raw/kv-cache/tp4-26b-startup.log) · [Prometheus 缓存配置](../results/raw/kv-cache/tp4-26b-cache.prom)

## 一条序列保留哪些位置

模型目录中的两份配置已与 Google 固定 revision 的 `config.json` 核对到字节。两款模型均每五个滑窗层后接一个全局层，窗口为 1024，跨层 KV 共享数为零。26B 的 TP4 将滑窗层的 8 个 KV 头分到四卡，每卡 2 个；全局层只有 2 个 KV 头，四个 rank 各持有 1 个，形成复制。[31B 实验配置](../configs/models/gemma-4-31B-it/config.json) · [26B 实验配置](../configs/models/gemma-4-26B-A4B-it/config.json) · [31B 官方修订](https://huggingface.co/google/gemma-4-31B-it/blob/842da3794eaa0b77d5f08bae87a17459d91ff475/config.json) · [26B 官方修订](https://huggingface.co/google/gemma-4-26B-A4B-it/blob/4d7ae4984b7db7de8f8457170b3f1a419ee76d52/config.json)

| 模型 | 层类型 | 层数 | 全模型 KV 头 | 每头维度 | 长序列每层保留位置 |
| --- | --- | ---: | ---: | ---: | --- |
| 31B | 滑窗 | 50 | 16 | 256 | 最近 1024 个 |
| 31B | 全局 | 10 | 4 | 512 | 完整历史 |
| 26B-A4B | 滑窗 | 25 | 8 | 256 | 最近 1024 个 |
| 26B-A4B | 全局 | 5 | 2 | 512 | 完整历史 |

每层每位置的本地字节数是 `2 × 本地 KV 头数 × 每头维度 × 元素字节数`，第一个 2 分别计入 K、V。在这两个模型上，全局层复用 K/V 投影权重，经过归一化和位置编码的结果仍按独立 K、V 缓存。对 26B TP4，滑窗层和全局层恰好各用 2048 B/位置。于是 25 个滑窗层只需 `25 × 1024 × 2048 = 50 MiB`，5 个全局层要用 `5 × 4096 × 2048 = 40 MiB`。这是理想保留量；页内空位、Prefill 同步在途的 token 以及前缀复用都会改变物理分配。[Gemma Attention 实现](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/model_executor/models/gemma4.py#L517)

## 引擎怎样得到 873,893

本例采用 BF16，基础块长 16，每组 5 层。26B 单块在 rank 上占 `16 × 2048 × 5 = 163,840 B`。启动时按既能容纳已算窗口、又能容纳单次在途 Prefill 的口径预算滑窗页。取在途上界 2048，则每个滑窗组预留 `ceil(min(4096, 1024 − 1 + 2048) / 16) + 1 = 193` 块，末尾加 1 处理窗口起点与块边界不齐。全局组需要 `4096 / 16 = 256` 块。五个滑窗组加一个全局组，每条满长请求的准入预算为 **1221 块**，即 **190.78125 MiB/卡**。[滑窗准入公式](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/v1/kv_cache_interface.py#L537) · [按 Attention 类别分组](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/v1/core/kv_cache_utils.py#L1200)

指标实录为 260,504 个池块，因此物理池为 `260504 × 163840 = 42,680,975,360 B`，即 **39.74976 GiB/卡**。容量口径为 `floor(260504 / 1221 × 4096) = 873893`，与引擎打印值一致。由这一预算得到的 213.35 条满长序列只表示池空间，可实际同时调度的条数还受 `max_num_seqs=4` 等配置约束。[池块与 token 容量原始指标](../results/raw/kv-cache/tp4-26b-cache.prom) · [引擎换算实现](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/v1/core/kv_cache_utils.py#L1847)

## 三组实测交叉核对

固定 4096 token、基础块长 16、在途预算 2048、PP1、BF16，每卡列出一条独立满长序列的预算。表中的有效内容与准入预算为理论值，池块数和日志容量来自各自服务；重算容量只使用块数和模型配置。31B 的全局页每 token 字节数较小，为统一物理页大小，每页可放 32 个全局 token。[页大小统一逻辑](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/v1/core/kv_cache_utils.py#L1036)

| 模型 | 有效内容/卡 | 准入预算/卡 | 实测池块数 | 重算池大小/卡 | 重算 / 日志容量（token） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 31B TP2 | 560 MiB | 1366.25 MiB | 18,201 | 22.2180 GiB | 68,207 / 68,207 |
| 31B TP4 | 280 MiB | 683.125 MiB | 61,102 | 37.2937 GiB | 228,978 / 228,978 |
| 26B-A4B TP4 | 90 MiB | 190.78125 MiB | 260,504 | 39.7498 GiB | 873,893 / 873,893 |

启动日志还给出 26B TP4 的 rank 0 权重加载 12.21 GiB、峰值 activation 0.13 GiB、实测 Graph pool 0.07 GiB。独立 workspace 与通信 buffer 没有单项计数，不能从剩余显存准确拆出。这三组都使用同一项目的 C500 Attention 调整。对照材料包括每个模型的原始指标和每类层的计算中间值。[31B TP2 指标](../results/raw/kv-cache/tp2-31b-cache.prom) · [31B TP4 指标](../results/raw/kv-cache/tp4-31b-cache.prom) · [26B 分项计算](../results/processed/kv-cache/26B-A4B-TP4-4096.json)

## 在实验仓库复算

```bash
python3 tools/kv_estimator/estimate.py configs/models/gemma-4-26B-A4B-it/config.json \
  --tp 4 --context 4096 --block 16 --inflight 2048 --pool-blocks 260504
python3 tests/correctness/test_kv_estimator.py
```

工具适用于两份固定 revision 的文本配置、未跨层共享的 KV 和普通混合分组。用 `--sequences` 可估算等长且无公共前缀的多请求预算。可选的 `--kv-dtype fp8_e4m3_per_tensor` 计算一字节 K/V 的页数据，量化比例因子另计。26B TP4 的有效内容由 90 MiB 变为 45 MiB。上表的整模型容量验证均为 BF16。[估算器](../tools/kv_estimator/estimate.py) · [回归用例](../tests/correctness/test_kv_estimator.py)

同一估算器还复算了 26B TP2 在两种调度步预算下的容量。把 2048 个在途 token 降为 512 后，每卡池仍约 28 GiB，准入上界却显著改变。四组服务的前缀命中、分块 Prefill 与编译及 Graph 对照均有逐请求记录。[26B TP2 的四组真实服务实验](../results/reports/kv-serving.md)

## 读取非连续物理页，改变块长与精度

先看调度侧分配空闲页的成本。在这台服务器的 CPU 上直接调用已安装 vLLM 的 `BlockPool`，对一条 4097-token 序列批量取页再还页。固定 2048 个池块，关闭前缀缓存，每个块长预热 10 次、正式交错测量 100 次。块长 16、32、64、128 分别需要 257、129、65、33 个块，最后一页空置 15、31、63、127 个 token 槽。按同一顺序，分配中位耗时为 **47.82、24.73、13.08、7.27 µs**，归还中位耗时为 **57.58、29.64、15.40、8.23 µs**。这里测的是 CPU 在单个空闲队列上操作块描述符，混合层型服务还要做多组准入、生成块表和设备侧读写。测量时同机另有模型服务。[主机分配器探针](../benchmarks/kv_cache/block_pool.py) · [逐次时间](../results/raw/kv-cache/block-pool.json)

在一张 C500 上，给 257 个历史位置分配倒序且不连续的物理页。在每两个有效页之间插入空页，尾页空槽写入哨兵值，再由块表恢复逻辑顺序。对 16、32、64、128 四种块长，尾页空槽分别为 15、31、63、127。用 256 维滑窗的 17 个 query 和 512 维全局层的单个 query 测试这四种布局。每种布局都运行 BF16 和每张量比例因子的 FP8 E4M3FN，16/16 个用例通过 FP32 参考核验；该数值检查不计时。[C500 逐例结果](../results/raw/attention/paged-kv-cases.json) · [数值探针](../tests/kernels/paged_kv.py)

BF16 与直接使用该份缓存的 FP32 参考之间，最大绝对误差为 0.003573。FP8 分别取非单位 K、V 比例因子 0.125 与 0.25，与解量化后 FP32 参考的最大差为 0.003153；若参考保留量化前的 K/V，最大差增至 0.056159。前一项检查实际页访问与解量化，后一项还包括 FP8 存储引入的误差。26B TP2 在整模型服务中的固定答案、目标 token 概率和吞吐已另行测量。[完整服务对照](../results/reports/kv-dtype-serving.md)

```bash
python3 -P scripts/c500_triton_attention/prepare.py
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD/scripts/c500_triton_attention${PYTHONPATH:+:$PYTHONPATH}" \
  python3 -P tests/kernels/paged_kv.py --output /tmp/c500-paged-kv.json
```

### 将同一份分页缓存换成 FP8，要多少空间和时间

沿用上面的固定输入，将块长定为 16。在空闲的一张 C500 上分别测两个形状。每个形状都为 K、V 各分配 34 个物理页，其中 17 个在本次块表中可达。下表列出的字节数从实际设备张量的 storage 读取，包含空页和尾页空位。两组都用 BF16 的 Q 与输出。[四组逐事件时长、存储字节与误差](../results/raw/attention/block16-dtype-events.json)

| 层型与输入 | KV 类型 | K + V 张量 | 同流事件（µs/次） | Attention kernel（µs/次） |
| --- | --- | ---: | ---: | ---: |
| 滑窗，17 个 query、256 维、2 个 KV 头 | BF16 | 1,088 KiB | 165.87 | 161.81 |
| 同上 | FP8 E4M3FN | 544 KiB | 144.50 | 139.79 |
| 全局，1 个 query、512 维、1 个 KV 头 | BF16 | 1,088 KiB | 656.83 | 646.26 |
| 同上 | FP8 E4M3FN | 544 KiB | 702.25 | 699.51 |

同流时间取 10 批、每批 24 次的每次平均值，再取中位数。设备 kernel 时间来自另一次 Kineto 采样，每组 24 个 `kernel_unified_attention` 的算术平均。每组均通过上文的 FP32 数值对照。FP8 把 K/V 存储减半，但这两个形状的时间变化方向相反。表中不包含块表、输出、分配器保留空间或生成 KV 的代价。探针单列了 K/V 缩放张量，滑窗一对共 16 字节，全局一对共 8 字节。26B TP2 整模型的两次实测中，单卡 KV 池均约 28.62 GiB，FP8 容纳的 token 数约为 BF16 的两倍。[服务容量、精度与吞吐](../results/reports/kv-dtype-serving.md)

复现时沿用上面的 `PYTHONPATH` 与设备选择，给同一个探针添加 `--measure-block16` 并用新的输出文件名。

后续整模型测试比较了单位比例、独立提示校准的逐层固定比例，以及原生逐 token/head 动态比例。在同一批 2,048 个参考位置上，三种 FP8 方案的 NLL 分别为 5.6894、5.6152、5.6626，BF16 为 5.5004。原生动态路径的比例值已从真实缓存页读回验证。相同的每卡 512 MiB 预算下，两种固定比例 FP8 分配 3,276 块，动态比例因额外元数据分配 3,226 块。[实际缩放路径与四组对照](../results/reports/kv-scales.md)
