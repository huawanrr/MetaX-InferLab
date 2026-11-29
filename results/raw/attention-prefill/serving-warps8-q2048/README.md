# 四卡 compiled 服务，8 warps 与窄 M32 对照

本轮从项目提交 `fbbef64` 启动，先运行 `warps8_q2048`，随后运行窄 M32。目录 `baseline/` 对应 `blockm32_q2048`。实际模块 SHA-256、运行命令、工作进程和回收记录分别位于 `modules/manifest.json`、每臂 `server/`、`provenance/` 和 `release.json`。计时请求与常规八题完成之后，四篇 WikiText 请求才逐篇启用观察器。

## 实测结果

两臂为同一台四卡 C500 上的 Gemma 4 31B TP4 服务。每组固定输入、生成 128 个 token、并发 1，预热一次后正式测三次。下表使用每臂三次耗时的中位数，降幅以这两个中位数计算。三组配对差值的中位数则分别为 8K 首 token 缩短 303.369 毫秒、墙钟缩短 350.197 毫秒，32K 分别缩短 4,639.902 和 4,642.256 毫秒。先运行 8 warps，后运行控制，固定顺序与时间的影响尚未拆开。[逐对测量](performance-compare.json) · [独立 SSE 复算](independent-replay.json)

| 输入 | 首 token，4 → 8 warps | TTFT 降幅 | 墙钟，4 → 8 warps | 墙钟降幅 | TPOT，4 → 8 warps |
|---|---:|---:|---:|---:|---:|
| 8,192 | 10.745 → 10.439 s | 2.85% | 18.995 → 18.644 s | 1.84% | 64.955 → 64.586 ms |
| 32,768 | 97.147 → 92.516 s | 4.77% | 113.363 → 108.739 s | 4.08% | 127.679 → 127.711 ms |

两臂均在本地计算了 163,840 个性能输入 token，逐请求缓存命中和外部 KV 均为零。八对性能请求的 128 个输出 ID、文本与停止原因均相同；墙钟终点与 SSE 的 `[DONE]` 到达时刻最多相隔 0.00554 毫秒。常规八题均答对 7/8，同错 `follow`；八题输出 ID 相同，全部 220 个参考 token 的对数概率逐位相同，平均 NLL 均为 0.065164 nats/token。[标准八题](quality-compare.json)

四篇自然文本各有两个完整的 2,048-token Prefill 分块，每块固定 128 个参考位置。1,024 个位置的 NLL 均逐位相同，平均为 7.191674 nats/token；四段各 64 个贪心输出 token 均相同。依据 32 份逐调用 JSONL 的实际 Triton 编译元数据，每臂的 320 次全局目标 launch 从 4 变为 8 warps，每臂 1,600 次窗口层 launch 保持 4 warps。此观察仅覆盖上述长文质量请求，性能计时期间的四个 worker 均报告观察器关闭。两臂分别于 10:00:17 与 10:12:50 UTC 完成回收。[长文逐位置得分](long-quality-scalar-comparison.json) · [逐卡 launch 复算](independent-warp-receipts.json) · [候选释放](warps8_q2048/release.json) · [控制释放](baseline/release.json)

## 复核现有记录

在仓库根目录运行下面的命令，使用一个尚不存在的输出文件。每次性能请求的原始 SSE、逐行到达时间、输入、服务端计数器、停止原因以及标准八题记录均在本目录。可分别查看三轮正式配对差、中位数和完成墙钟与 SSE 结束事件的间隔。

```bash
p=results/raw/attention-prefill/serving-warps8-q2048
tmp=$(mktemp -d)
python3 "$p/independent_replay.py" "$p" "$tmp/service-replay.json"
python3 "$p/check_wikitext_scalars.py" "$p/long-quality-scalar-comparison.json"
python3 "$p/check_warp_receipts.py" "$p" --output "$tmp/warps.json"
```

自然文本部分公开每个固定位置的两臂负对数似然、输入及生成序列散列、首次分叉位置、四卡逐段观察回执与 Prometheus 原件。公开标量足以复算总体、分段和分篇统计。完整输入、原始 HTTP 请求与响应、逐位置参考 token ID 及贪心输出序列保存在私有原件包。318 个现场文件均已核对 SHA-256，其中 298 份原件逐字节公开，20 份含可逆语料的原件保存在私有包；另列 4 个生成的 Python 字节码文件的散列。逐字节重放这八个历史 HTTP 交换需要私有原件。[文件映射和校验和](artifact-manifest.json) · [公开输入来源与窗口散列](wikitext-input-provenance.json) · [逐位置得分与生成摘要](long-quality-scalar-comparison.json)

每篇自然文本各有四个 rank 的逐调用 JSONL，包含实际 Triton 编译对象返回的 warp 数。复算程序按请求 ID 对齐开始和结束回执，逐层核对 10 个全局层及 50 个窗口层在两个 Prefill 分块的 `compiled.num_warps`、网格和 launch 参数。[实际 warp 使用与逐卡统计](independent-warp-receipts.json)

完整原件持有人可以从保存的请求、响应、前后指标和观察回执重新构造原始结果，输出写到新位置。

```bash
python3 "$p/source/long_quality.py" compare \
  --baseline "$private/baseline/long-quality" \
  --candidate "$private/warps8_q2048/long-quality" \
  --output "$tmp/rebuilt-private-compare.json"
```

这里 `private` 指向已经核对 SHA-256 的私有包解压目录，本轮完整重放生成的比较 JSON 与现场原件 SHA-256 相同。私有原件持有人也可以用 [公开投影程序](project_public_evidence.py) 把私有包另行投影到新目录。重建的完整比较含参考和输出 token ID，沿用私有保存范围。

## 重新运行相同输入

在具备同版 MACA、Triton、vLLM、31B 模型权重和四张空闲 C500 的机器上使用下列命令。构造输入需要 pyarrow 和 tokenizers；准备程序校验原始 parquet、31B tokenizer、文章正文与长度，并依据固定行范围和偏移截取四个 4,096-token 窗口。公共语料为 Salesforce WikiText-2 raw test，数据卡列出 CC BY-SA 3.0 与 GFDL。[数据卡和许可](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/README.md)

```bash
cd /data/MetaX-InferLab/repo
scratch=$(mktemp -d /data/MetaX-InferLab/runs/attention-warps8-replay-XXXXXX)
mkdir "$scratch/src"
git archive fbbef646e6608ba7a9001d0dcd2ca15fea2d2c07 | tar -x -C "$scratch/src"
cd "$scratch/src"
rev=b08601e04326c79dfdd32d625aee71d232d685c3
curl --fail --location --silent --show-error \
  "https://huggingface.co/datasets/Salesforce/wikitext/resolve/$rev/wikitext-2-raw-v1/test-00000-of-00001.parquet" \
  --output "$scratch/test.parquet"
/opt/conda/bin/python -P kernels/attention_prefill/long_quality.py prepare \
  --parquet "$scratch/test.parquet" --model-dir /data/models/gemma-4-31B-it \
  --output "$scratch/samples.json"
PYTHONFAULTHANDLER=1 bash kernels/attention_prefill/run_serving_compare.sh \
  "$scratch/run" compiled warps8_q2048 candidate-first "$scratch/samples.json"
```

复跑会产生新的请求 ID、cache salt、时间戳和现场测量。数据版本和分词器锁定用于重建输入窗口；历史服务器响应仍以原件和其散列为准。
