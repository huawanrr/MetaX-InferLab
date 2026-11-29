# Gemma 4 26B 的 BF16 与 FP8 KV 服务对照

两张 C500 服务同一份 BF16 权重。将 KV 改为 FP8 后，每卡仍使用约 **28.62 GiB** 的缓存池，引擎可容纳的 token 从 **351,499 增到 703,001**。八道固定题的生成 token 全部与 BF16 一致。另用同形热身、三波四并发复测，BF16 和 FP8 分别为 **36.955 和 36.950 输出 token/s**。

## 两次服务改了什么

GPU 0 和 1 上各有一个 TP rank，使用同一份 Gemma 4 26B-A4B-it 权重、相同的 512 维 Triton 兼容调整。两组都指定 `--dtype bfloat16`。两次启动分别使用 `--kv-cache-dtype bfloat16` 与 `--kv-cache-dtype fp8_e4m3`。上下文上限 4,096，分块 Prefill 的每步预算为 2,048 token，最多四条并发序列，每卡显存预算为 0.85。两组都关闭前缀缓存并启用 eager。[启动脚本](../../benchmarks/kv_cache/dtype.sh)

两个 safetensors 文件的 1,013 个权重张量均为 BF16，合计 51,611,872,412 字节。索引中没有 K/V 量化比例因子。每个 worker 在引擎完成缓存分配后，再读取各层的 K/V scale、绑定的缓存张量与各自的底层 storage。多个层视图可能共用一块 storage，因此将物理池按 storage 去重，再和引擎申请的字节数、估算器的计算值核对。采集只在启动时执行。[权重张量头](../raw/inventory/gemma-26b-weight-headers.json) · [逐 rank 采集代码](../../benchmarks/kv_cache/kv_dtype_worker.py) · [容量核对代码](../../benchmarks/kv_cache/summarize_dtype.py)

## 一卡给了同样的显存，能放多少 KV

| 同一 TP rank 上的观测 | BF16 KV | FP8 E4M3FN KV |
| --- | ---: | ---: |
| 绑定的滑窗层 / 全局层 | 25 / 5 | 25 / 5 |
| K/V 底层 storage 数 | 5 | 5 |
| 实际缓存池 | 30,735,073,280 B | 30,735,237,120 B |
| 物理块数 | 93,796 | 187,593 |
| 单条 4,096-token 请求的有效 K/V | 140 MiB | 70 MiB |
| 计入调度步和整页的单请求准入预算 | 341.5625 MiB | 170.78125 MiB |
| 引擎报告的 token 容量 | 351,499 | 703,001 |

两张卡分别取得同样结果。表中单请求大小由真实层配置推导，物理块数与 storage 字节来自 worker。实测池都约 28.62 GiB，FP8 每个元素占用的字节减半，使同样的预算容纳了约两倍 token。服务仍把调度中的并发序列数限制在 4，实际负载也远未填满物理池。[BF16 两个 rank](../raw/kv-dtype-serving/bf16/worker/) · [FP8 两个 rank](../raw/kv-dtype-serving/fp8/worker/) · [两组容量复算](../processed/kv-dtype-serving.json)

两组所有层的 K/V scale 都是 1.0。FP8 服务绑定的 30 个张量视图在 PyTorch 中报告为 `uint8`，MetaX Triton 的读、写路径将字节解释为平台的 `torch.float8_e4m3fn` 并使用层内 scale。比例因子来自此模型和后端的默认值，其他权重和校准策略需要重新测量。[后端与源码指纹](../raw/kv-dtype-serving/provenance.json)

## 同一个问题，答复是否改变

先用固定聊天模板把八个问题转成输入 ID，再用同一随机种子、温度 0 生成。两组的 **8/8 条回复生成了完全相同的 token ID，按标准答案均为 7/8**。两组都能按顺序读出 16 个编号，对应 2,858 输入、127 输出 token。两组都在同一道二跳查找题中给出 `149975`，标准答案为 `521222`。[逐题对照](../raw/kv-dtype-serving/quality-comparison.json) · [二跳题的完整回答](../raw/kv-dtype-serving/fp8/quality/follow.json)

另一次请求把标准答案的 token 接在相同提示后，只计这些目标 token 的负对数概率。全部 220 个目标 token 的平均值为 BF16 **0.039068**、FP8 **0.038630**。即使贪心输出相同，模型赋给目标答案的概率仍会改变。八个固定问题覆盖了简单运算、长表查找与顺序作答，仍不足以判断开放式对话或其他领域的质量。[题目与评分程序](../../benchmarks/kv_cache/quality.py) · [两组逐项分数](../raw/kv-dtype-serving/quality-comparison.json)

## 相同输入需要等多久

两次服务各预热一次，再发 18 条正式请求。输出固定为 24 token，所有请求都核对了流结束标记、逐块 token 计数和服务端 usage。两组输入文件的 SHA-256 相同。串行组各发 3 条，四并发组发 3 波、每波两条 1,536-token 输入和两条 128-token 输入。表中 TTFT 与 TPOT 为客户端逐请求中位数，输出吞吐按每个负载段的所有输出 token 除以端到端墙钟时间。[BF16 逐请求记录](../raw/kv-dtype-serving/bf16/performance/requests.jsonl) · [FP8 逐请求记录](../raw/kv-dtype-serving/fp8/performance/requests.jsonl)

| 输入与并发 | BF16 / FP8 TTFT（ms） | BF16 / FP8 TPOT（ms） | BF16 / FP8 输出 token/s |
| --- | ---: | ---: | ---: |
| 1,536，同一提示，串行 | 539.32 / 489.01 | 71.33 / 62.68 | 10.86 / 12.25 |
| 1,536，三个不同提示，串行 | 539.14 / 491.37 | 65.95 / 61.73 | 11.51 / 12.52 |
| 1,536 与 128 混合，四并发 | 1,098.47 / 832.92 | 69.21 / 90.68 | 35.99 / 14.33 |

两组的前缀计数都没有增加。四并发首波中，最长一条请求在 BF16 用了 2.83 秒，在 FP8 用了 **15.02 秒**。第二、三波的最长请求分别为 BF16 2.59、2.57 秒，FP8 2.56、2.51 秒。首波仍计入表中，三波合计对这一个慢样本很敏感。[BF16 各负载摘要](../raw/kv-dtype-serving/bf16/performance/summary.json) · [FP8 各负载摘要](../raw/kv-dtype-serving/fp8/performance/summary.json)

正式运行使用 UTC。BF16 计时窗口为 2026-11-29 03:36:16–03:36:40，FP8 为 03:39:31–03:40:18。权重的后台哈希核对此前已结束，同机其他卡和宿主资源没有物理隔离。第一次启动 BF16 时，部署目录的旧版客户端在发送请求前因导入失败退出。修正部署脚本后，在新运行目录完成了两组正式测试。[最初的导入错误与服务退出记录](../raw/kv-dtype-serving/initial-client-import/) · [成功运行校验清单](../raw/kv-dtype-serving/checksums.json)

## 把第一波留给热身，再测同样的三波

换到同一对 GPU 2、3，按 BF16、FP8 顺序分别重新启动服务，保留原先的 TP2、eager、缓存预算和 4,096 上下文配置。每组先用第一波的四条提示热身，再按原顺序发三波。每个客户端线程到达起跑点后同时放行，最后一个响应完成时停止墙钟。每波固定生成 4 × 24 = 96 token，正式吞吐为 288 个输出 token 除以三次墙钟时间之和。四份运行输入文件逐字节相同。[测量入口](../../benchmarks/kv_cache/mixed_waves.py) · [BF16 逐波数据](../raw/kv-dtype-warm/bf16/waves/summary.json) · [FP8 逐波数据](../raw/kv-dtype-warm/fp8/waves/summary.json)

| 波次 | BF16 墙钟（s） | BF16 输出 token/s | FP8 墙钟（s） | FP8 输出 token/s |
| --- | ---: | ---: | ---: | ---: |
| 热身 | 3.836 | 25.03 | 3.042 | 31.56 |
| 正式 1 | 2.582 | 37.18 | 2.590 | 37.06 |
| 正式 2 | 2.545 | 37.73 | 2.742 | 35.01 |
| 正式 3 | 2.666 | 36.00 | 2.462 | 39.00 |
| 三波合计 | 7.793 | **36.955** | 7.794 | **36.950** |

这次两组经过同形热身后，混合吞吐相差约 0.016%，首次 FP8 慢波没有重现。原 FP8 日志确实记录过 `kernel_unified_attention` 和 `reduce_segments` 的 Triton JIT 告警，但它们分别位于 UTC 03:39:35 和 03:39:41，均出现在第一道算术题的回复之前。当时还没发送混合请求，缺少把 15.02 秒定位到某个操作的设备时间线。[原服务日志事件顺序与文件指纹](../raw/kv-dtype-warm/provenance.json)

这次补测的 BF16 窗口为 UTC 03:44:15–03:44:27，FP8 窗口为 03:46:41–03:46:53。同时 GPU 0、1 正分别为另一项自然语料评分实验启动 BF16、FP8 服务，宿主 CPU 和存储共享。每波前后都记录了四张卡的显存与瞬时利用率；这些查询位于墙钟计时之外。这三波足以复核固定输入和并发 4 下的吞吐，尚不能估计生产流量的尾延迟。[同机任务时刻](../raw/kv-dtype-warm/provenance.json) · [逐波原件及校验和](../raw/kv-dtype-warm/checksums.json)

## 复现

在本项目的 C500 镜像中，从仓库根目录执行。单个端点使用两个 GPU，脚本回收第一组服务后，用同一端口启动第二组。可以单独运行 `start`、`performance`、`quality` 和 `stop`，每个动作的第三个参数选择 `bf16` 或 `fp8`。这两组实测的启动脚本另存原件。仓内复现入口补了重复启动和重复写入时间记录的保护，两组推理参数一致。[实测时的脚本快照](../raw/kv-dtype-serving/executed-dtype.sh.txt)

```bash
python3 -P scripts/c500_triton_attention/prepare.py
run=$(mktemp -d /data/kv-dtype-XXXXXX)
C500_KV_GPUS=0,1 C500_KV_PORT=18326 bash benchmarks/kv_cache/dtype.sh all "$run"
python3 benchmarks/kv_cache/summarize_dtype.py "$run"

# 混合负载复测复用同一份已记录输入。
warm=$(mktemp -d /data/kv-mixed-warm-XXXXXX)
export C500_KV_GPUS=2,3 C500_KV_PORT=18327
for arm in bf16 fp8; do
  (
    set -e
    bash benchmarks/kv_cache/dtype.sh start "$warm" "$arm" || exit 1
    trap 'bash benchmarks/kv_cache/dtype.sh stop "$warm" "$arm"' EXIT
    python3 benchmarks/kv_cache/mixed_waves.py --endpoint http://127.0.0.1:18327 \
      --model gemma-4-26B-A4B-it --prompt-file "$run/bf16/performance/prompt_ids.json" \
      --output "$warm/$arm/waves"
  ) || exit 1
done
```
