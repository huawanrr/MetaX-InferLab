# 31B 四卡服务 · 滑窗 Attention 的流水级数

两臂都使用 Gemma 4 31B IT、BF16、TP4 和全局层 8 warps。候选只把 2,048-token 完整分块中 H256 滑窗层的流水级数从 3 调到 1，两次服务都使用每卡 36 GiB KV 预算。四次池快照的 GPU block 数均为 58,982，抢占计数均为零。[实际启动参数与四卡指纹](runtime-pair.json) · [KV 快照对照](kv-pair.json)

## 同一批请求的时延

每种输入先热身一次，再发送三轮正式请求。表中使用各臂三轮中位数，固定单并发、贪心输出 128 个 token。每对输入与采样参数相同，每次使用独立缓存盐。实际运行顺序为 **滑窗 stage 1 候选 → 全局 8 warps 对照**，两臂分别在一次服务进程的生命周期内测完，顺序与时段效应仍在。[现场逐轮配对](performance-compare.json) · [独立重放](independent-replay.json)

| 输入 token | 首 token 时延，对照 → 候选（s） | 变化 | 整次请求，对照 → 候选（s） | 变化 | TPOT，对照 → 候选（ms） |
|---:|---:|---:|---:|---:|---:|
| 8,192 | 10.445 → 8.400 | -19.58% | 18.682 → 16.633 | -10.97% | 64.782 → 64.646 |
| 32,768 | 92.518 → 83.875 | -9.34% | 108.737 → 100.105 | -7.94% | 127.706 → 127.833 |

16 条性能响应（含热身）逐条解开 SSE 后，八对生成序列的 1,024 个位置中有 1,024 个 ID 相同。每次请求的服务端计数都显示输入全量本地计算，前缀命中、外部 KV 均为零。首 token 时刻来自承载第一个输出 ID 的 SSE 行。整次墙钟以读到 `[DONE]` 后单独的一次单调时钟采样为终点，实测两者最大相隔 0.006776 ms。[一个正式请求的原始 SSE](baseline/perf/i8192-r1/response.sse.gz) · [到达时间](baseline/perf/i8192-r1/line-arrivals-ms.json)

## 质量与实际分派

八道固定问答的规范化正确数为 7/8 → 7/8，8/8 对生成 ID 完全相同。另对四篇固定 WikiText 窗口，在每篇两个完整分块的末尾各选 128 个位置。1,024 个参考位置中有 0 个 NLL 不同，平均 NLL 为 7.191674 → 7.191674 nats/token。四篇各续写 64 个 token，其中 0 篇出现生成 ID 分叉。此结果描述这些固定样本。[固定八题](quality-compare.json) · [自然文逐位置 NLL](long-quality-scalar-comparison.json) · [语料与 tokenizer 指纹](wikitext-input-provenance.json)

计时期间四个 rank 的观察器均关闭。四篇自然文质量请求各自用 begin/end RPC 包围，32 份原始 JSONL 逐条保留每层实际返回的 Triton 编译元数据。可结合服务进程实际装载的机器码与单算子编译产物逐卡核对。[服务与微基准机器码](../window-stage1-serving-codegen/README.md)

- `warps8_q2048`：H256 的 1,600 次调用为 4 warps / 3 stages，H512 的 320 次调用为 8 warps / 1 stages。
- `window_stage1_q2048`：H256 的 1,600 次调用为 4 warps / 1 stages，H512 的 320 次调用为 8 warps / 1 stages。

## 复算

仓库根目录运行以下命令。公开记录可重放性能 SSE、固定问答、KV 配置、自然文逐位置标量和每个 rank 的原始 launch。完整自然文 HTTP 已在本地私有原件上另做一次重放，两次得到相同摘要。公开证据保留每篇输入与生成 ID 序列的哈希，原始文件的尺寸与 SHA256 列入清单。[文件清单](artifact-manifest.json) · [控制释放](baseline/release.json) · [候选释放](window_stage1_q2048/release.json)

```bash
p=results/raw/attention-prefill/serving-window-stage1
tmp=$(mktemp -d)
python3 "$p/replay.py" "$p" --repo . --output "$tmp/replay.json"
cmp "$p/independent-replay.json" "$tmp/replay.json"
```
