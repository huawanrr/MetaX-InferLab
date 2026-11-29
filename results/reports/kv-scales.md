# 给 Gemma 4 的 FP8 KV 选择 scale

同一份 Gemma 4 26B-A4B-it 权重、同一批 WikiText 参考 token，BF16 KV 的平均负对数似然（NLL）为 **5.50038**。使用 FP8 并把 K/V scale 固定为 1，NLL 升至 **5.68942**。用一个独立提示估计各层的 K/V 比例因子后，NLL 降至 **5.61525**，缩小了本样本约 39.2% 的 NLL 差距。镜像原生的逐 token、逐 KV 头动态缩放也完成了同组实验，NLL 为 **5.66261**。

写入固定比例因子的 FP8 缓存时，后端先将元素除以 scale，再以 E4M3FN 保存。Attention 读出时乘回同一 scale。换一个比例因子，能表示的范围和量化间距都会改变。

## 哪些 scale 真正进入了后端

镜像使用 vLLM 0.28.0。安装版的 `CacheConfig` 字段和 `EngineArgs` 选项均未包含 `--calculate-kv-scales`，真实 `vllm serve` 对此参数返回退出码 2，报未识别的参数。原生缓存类型列表包含 `fp8_e4m3` 和 `fp8_per_token_head`。前者读取每层 K、V 各一个固定比例因子，后者在写入每个 token 的每个 KV 头时计算比例因子。[实机参数检查](../raw/kv-scales/cli-check.txt)

固定校准组沿用原生 `fp8_e4m3` 读写 kernel，增加本仓的实验 worker。先用 BF16 运行一条独立的英文校准提示。内容来自人工编写的气象站观察记录，复用文本后截取前 256 个 token，在四个各含 64 token 的调度步写入缓存。探针仅在这个请求上从实际交给写缓存方法的 K、V 分别读取绝对最大值。WikiText 的 16 个评分窗口随后才送入服务。[固定校准文本和推导方法](../../benchmarks/kv_cache/scales/calibrate.py) · [写缓存观察与安装位置](../../benchmarks/kv_cache/scales/scale_worker.py)

对每层的 K 和 V，在两张 TP 卡、所有校准 token 与局部 KV 头之间分别取最大绝对值，再除以 E4M3FN 的最大有限值 448，scale 下限为 0.000001。30 个 K scale 的范围为 0.001369–0.003993，30 个 V scale 为 0.022182–0.046038。下一次 FP8 服务在分配缓存之后、第一条 HTTP 请求之前，将这 60 个值写入注意力层的设备比例因子，并同步其主机副本。这一步由实验 worker 执行。每次正式打分前，各候选配置均先处理同一校准提示，BF16 和单位 FP8 也按相同顺序重跑。[冻结的逐层极值和比例因子](../raw/kv-scales/static-scales.json) · [TP0 实际读回的值](../raw/kv-scales/calibrated/layers-rank0.json) · [TP1 实际读回的值](../raw/kv-scales/calibrated/layers-rank1.json)

## 在 2,048 个相同位置上比较

| KV 方案 | 平均 NLL | 样本困惑度 | 相对 BF16 的平均 NLL 增量 | 逐 token NLL 绝对变化中位数 |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 5.500377 | 244.784 | 0 | 0 |
| FP8，K/V scale 均为 1 | 5.689424 | 295.723 | 0.189047 | 0.594559 |
| FP8，固定每层校准值 | 5.615247 | 274.581 | 0.114870 | 0.460526 |
| FP8，逐 token、逐 KV 头动态缩放 | 5.662609 | 287.899 | 0.162232 | 0.545750 |

困惑度取平均 NLL 的自然指数，分母是 16 篇不同文章各 128 个参考 token。相对 BF16，样本困惑度在单位 scale 下高 20.81%，逐层校准后高 12.17%，逐 token、逐头缩放时高 17.61%。BF16 和单位 scale 两组都重现了上一轮全部 2,048 个逐位置分数。这些数据来自单个模型 revision、单个校准提示和小规模分块语料，不能据此推断其他题材、长上下文或自由生成的表现。[逐窗与逐位置比较](../raw/kv-scales/comparison.json) · [校准组的原始分数](../raw/kv-scales/calibrated/scores.json) · [四个查询块的原始区间](../raw/kv-scales/calibrated/chunks.jsonl)

### 原生动态缩放是在何时发生的

将 `--kv-cache-dtype` 设为 `fp8_per_token_head` 后，写页 kernel 每次分别取当前 token、当前头的 K 和 V 向量绝对最大值，除以 448，并将结果限制为至少 0.000001。比例因子与量化数据一起存入物理页。首个校准请求在此用作观察窗口；之后每次写 WikiText 请求的 K/V 都重新计算，其结果不依赖前一个请求拟合的固定值。[实际启动命令](../raw/kv-scales/tokenhead/server/command.sh) · [写页和分配源码指纹](../raw/kv-scales/provenance.json)

两卡、30 层、256 个校准位置共从有效页槽读取 **53,760 个 K scale 和 53,760 个 V scale**。K 的范围为 0.0004011–0.0039934，V 为 0.0050572–0.0463170。与同次写入前向量的计算值相比，最大绝对差分别为 4.66×10⁻¹⁰、3.73×10⁻⁹。该组层对象上的静态标量仍然是 1，检测动态比例因子要读取当前 token 的物理页槽。相同的每卡 512 MiB 缓存预算给两种固定 FP8 各 3,276 个物理块，给带比例因子的逐头格式 3,226 个。[TP0 逐层逐槽读数](../raw/kv-scales/tokenhead/calibration-rank0.jsonl) · [TP1 逐层逐槽读数](../raw/kv-scales/tokenhead/calibration-rank1.jsonl) · [缓存分配记录](../raw/kv-scales/tokenhead/layers-rank0.json) · [动态组的逐 token 得分](../raw/kv-scales/tokenhead/scores.json)

## 对照条件与复现

GPU 2、3 上运行 TP2、eager、单并发，前缀缓存关闭，最大上下文 512，每卡 KV 预算 512 MiB。实测速度未作为本组的比较指标。每个评分窗口使用 256 个固定输入 ID，给后 128 个参考 token 打分。调度器在每个窗口记录四个连续的 64-token 查询块，并验证没有抢占。公开记录保留窗口哈希、逐 token 对数概率与调度边界。私有 WikiText 输入按原实验的准备脚本重建。[语料抽样与评分定义](wikitext-kv.md) · [统一启动与回收](../../benchmarks/kv_cache/scales/run.sh)

```bash
run=$(mktemp -d /data/kv-scales-XXXXXX)
# samples 为按语料报告生成的私有 samples.json 的路径。
for arm in bf16 unit calibrated tokenhead; do
  bash benchmarks/kv_cache/scales/run.sh "$run" "$samples" "$arm" || break
done
python3 benchmarks/kv_cache/scales/compare_scales.py "$run" --earlier results/raw/wikitext-kv
```
