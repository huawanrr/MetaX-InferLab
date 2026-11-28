# 相同的 1536 个输入 token，首 token 要等多久

在两张 C500 上运行 Gemma 4 26B-A4B-it，如果一条 1536-token 提示已经处理过，开启前缀缓存后，再发同一提示的首 token 等待中位数为 **88.46 ms**；关闭时为 **520.25 ms**。换成同长度、内容各异的随机提示，两组分别为 **523.19 ms 和 523.72 ms**。每个数字是三条独立请求的客户端观察值。开启前缀缓存的重复请求命中 4512 / 4608 个被查询 token（97.92%），三条新提示均零命中。[逐请求记录](../raw/kv-ablation-20261128/baseline/workload/requests.jsonl) · [计数器起点](../raw/kv-ablation-20261128/baseline/workload/repeated_prefix-before.prom) · [计数器终点](../raw/kv-ablation-20261128/baseline/workload/repeated_prefix-after.prom)

![在相同 1536-token 提示复用与无复用两种情况下对照开启与关闭前缀缓存的请求，圆点为实测值，数字为中位数](../figures/prefix-ttft.png)

## 四组服务怎样比较

使用 GPU 2 和 3，BF16、TP2、4096 上下文、最多 4 条序列、显存预算 0.85、相同的 Triton Attention 调整。每组都重新启动，先问已知答案的算术题，接着对同一组固定 token ID 做一次预热和 18 次计时。每次固定生成 24 token，通过 SSE 的 token ID、usage 和流结束标记三重核对。逐组输入文件的 SHA-256 相同。重复提示与新提示各串行请求 3 次；混合负载按 3 波发送，每波 4 条并发请求，两条长 1536、两条长 128，各波的 token 内容不同。四组共 **72/72 正式请求**成功。[工作负载代码](../../benchmarks/kv_cache/client.py) · [四组复核后的数据](../processed/kv-cache/serving-ablation.json)

| 配置 | 重复提示 TTFT P50（ms） | 新提示 TTFT P50（ms） | 新提示 TPOT P50（ms） | 混合 TTFT / TPOT P50（ms） | 混合输出 token/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefix on，调度预算 2048，编译 + Graph | 88.46 | 523.19 | 17.42 | 1067.68 / 27.09 | 28.77 |
| 仅关闭 Prefix | 520.25 | 523.72 | 17.43 | 1062.46 / 27.51 | 56.13 |
| 仅将调度预算改为 512 | 85.55 | 622.80 | 17.70 | 1036.66 / 49.58 | 26.57 |
| 仅指定 `--enforce-eager` | 91.62 | 531.11 | 58.77 | 1074.28 / 74.04 | 14.84 |

**预算从 2048 改为 512。** `max_num_batched_tokens` 是每个调度步可处理的总 token 预算。1536 个全新 token 在 512 预算下至少跨三步。本次串行新提示的首 token 中位数增加 99.61 ms，混合负载的 TPOT 从 27.09 增至 49.58 ms。全程均开启 chunked prefill。表中 TTFT 含排队及响应传输；这些请求未独立计量 GPU 的 Prefill kernel 耗时。[基准命令](../raw/kv-ablation-20261128/baseline/command.sh) · [512 配置](../raw/kv-ablation-20261128/small_chunk/command.sh) · [512 分长度数据](../raw/kv-ablation-20261128/small_chunk/workload/summary.json)

同一变化也影响启动时的 KV 容量预测。2048 组和 512 组每卡 KV 池分别约 28.19、28.27 GiB，满长单请求的准入预算从 341.5625 降至 191.5625 MiB。代入实测 92,384 和 92,640 个池块，估算器分别重算出 **346,207** 和 **619,010** token，与引擎一致。两组都限制最多 4 条并发序列。[基准缓存指标](../raw/kv-ablation-20261128/baseline/workload/repeated_prefix-before.prom) · [512 配置缓存指标](../raw/kv-ablation-20261128/small_chunk/workload/repeated_prefix-before.prom) · [计算方法](../../docs/03_kv_cache.md)

**编译 + Graph 与 eager。** 基准 rank 0 完成 Graph 捕获用了 9 秒，实测 Graph pool 约 0.07 GiB。切换 eager 后独立新提示的 TPOT 从 17.42 增至 58.77 ms，TTFT 从 523.19 到 531.11 ms。`--enforce-eager` 同时改变编译与 Graph 执行路径，所以这组差异归于整体运行模式。四组都只独立启动一次，同机的其他 GPU 在部分时段也在运行算子或模型实验。机器的 CPU 与文件系统共享，可能影响绝对耗时。[基准启动摘录](../raw/kv-ablation-20261128/baseline/startup.excerpt.txt) · [eager 启动摘录](../raw/kv-ablation-20261128/eager/startup.excerpt.txt)

**混合负载的首波影响很大。** 基准首波最慢请求总耗时 6.59 秒，后两波分别为 1.69 和 1.72 秒。512 预算组首波最慢为 6.94 秒。三波汇总保留了这些请求，因此不能把表中 28.77 与 56.13 token/s 的差归因于缓存开关；两组混合请求均零命中。仅取后两波，基准 TTFT / TPOT 中位数为 1065.82 / 26.99 ms，关闭 Prefix 为 1062.19 / 27.35 ms，512 预算为 733.27 / 50.16 ms。并发启动次序受操作系统调度影响，小样本只支持对本次请求集作说明。[基准三波记录](../raw/kv-ablation-20261128/baseline/workload/requests.jsonl) · [关闭 Prefix 的三波记录](../raw/kv-ablation-20261128/no_prefix/workload/requests.jsonl)

## 复现

```bash
# 在同镜像的实验仓库根目录运行，GPU2、3 和本机端口 18322 需可用。
python3 -P scripts/c500_triton_attention/prepare.py
run=$(mktemp -d /data/kv-ablation-XXXXXX)
bash benchmarks/kv_cache/run.sh "$run"
python3 benchmarks/kv_cache/compare.py "$run"

# 仅从本仓已记录的数据重新核对、画图。画图需要 matplotlib。
python3 benchmarks/kv_cache/compare.py results/raw/kv-ablation-20261128
python3 benchmarks/kv_cache/plot_prefix.py results/raw/kv-ablation-20261128 /tmp/prefix-ttft.png
```

原始 run 为 `kv-ablation-VWQjPA`。仓库归档保留四组实际启动命令、各组启动与就绪时刻、启动日志摘录、输入 ID、语义回复、请求计时、各负载前后计数器以及总作业退出状态。按清单核对了 57 个文件。[原始记录及 SHA-256](../raw/kv-ablation-20261128/sha256.json) · [作业退出状态](../raw/kv-ablation-20261128/exit.status)
