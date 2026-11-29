# 四卡 compiled 服务，PV 与窄 M32 对照

本轮从项目提交 `f3b763e` 启动，先运行 `pvacc_q2048`，随后运行窄 M32。目录 `baseline/` 对应 `blockm32_q2048`。实际模块 SHA-256、运行命令、工作进程和回收记录分别位于 `modules/manifest.json`、每臂 `server/`、`provenance/` 和 `release.json`。计时请求与常规八题完成之后，四篇 WikiText 请求才逐篇启用观察器。

## 复核现有记录

在仓库根目录运行下面的命令，使用一个尚不存在的输出文件。每次性能请求的原始 SSE、逐行到达时间、输入、服务端计数器、停止原因以及标准八题记录均在本目录。可分别查看三轮正式配对差、中位数和完成墙钟与 SSE 结束事件的间隔。

```bash
p=results/raw/attention-prefill/serving-pvacc-q2048
tmp=$(mktemp -d)
python3 "$p/independent_replay.py" "$p" "$tmp/service-replay.json"
python3 "$p/check_wikitext_scalars.py" "$p/long-quality-scalar-comparison.json"
```

自然文本部分公开每个固定位置的两臂负对数似然、输入及生成序列散列、首次分叉位置、四卡逐段观察回执与 Prometheus 原件。公开标量足以复算总体、分段和分篇统计。完整输入、原始 HTTP 请求与响应、逐位置参考 token ID 及贪心输出序列保存在私有原件包。此次保留 300 个逐字节相同的公开原件，另有 21 个含语料或可逆 token 序列的原件仅在私有包。公开清单可按相对路径、长度及 SHA-256 核对全部 321 个文件。逐字节重放这八个历史 HTTP 交换需要私有原件。[文件映射和校验和](artifact-manifest.json) · [公开输入来源与窗口散列](wikitext-input-provenance.json) · [逐位置得分与生成摘要](long-quality-scalar-comparison.json)

完整原件持有人可以从保存的请求、响应、前后指标和观察回执重新构造原始结果，输出写到新位置。

```bash
python3 "$p/source/long_quality.py" compare \
  --baseline "$private/baseline/long-quality" \
  --candidate "$private/pvacc_q2048/long-quality" \
  --output "$tmp/rebuilt-private-compare.json"
```

这里 `private` 指向已经核对 SHA-256 的私有包解压目录，本轮完整重放生成的比较 JSON 与现场原件 SHA-256 相同。私有原件持有人也可以用 [公开投影程序](project_public_evidence.py) 把私有包另行投影到新目录。重建的完整比较含参考和输出 token ID，沿用私有保存范围。

另一个纯标准库检查器直接解析八份原始 HTTP、四卡逐调用记录与历史 SSE，并将本轮窄 M32 的固定任务与前轮同源码服务比较。其 [公开摘要](independent-quality/summary.json) 只含散列、标量与计数，复算仍需要私有包。

```bash
python3 "$p/independent-quality/audit.py" "$private" \
  results/raw/attention-prefill/serving-compiled/blockm32_q2048 \
  --output "$tmp/independent-quality.json"
```

## 重新运行相同输入

在具备同版 MACA、Triton、vLLM、31B 模型权重和四张空闲 C500 的机器上使用下列命令。构造输入需要 pyarrow 和 tokenizers；准备程序校验原始 parquet、31B tokenizer、文章正文与长度，并依据固定行范围和偏移截取四个 4,096-token 窗口。公共语料为 Salesforce WikiText-2 raw test，数据卡列出 CC BY-SA 3.0 与 GFDL。[数据卡和许可](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/README.md)

```bash
cd /data/MetaX-InferLab/repo
scratch=$(mktemp -d /data/MetaX-InferLab/runs/attention-pv-replay-XXXXXX)
rev=b08601e04326c79dfdd32d625aee71d232d685c3
curl --fail --location --silent --show-error \
  "https://huggingface.co/datasets/Salesforce/wikitext/resolve/$rev/wikitext-2-raw-v1/test-00000-of-00001.parquet" \
  --output "$scratch/test.parquet"
/opt/conda/bin/python -P kernels/attention_prefill/long_quality.py prepare \
  --parquet "$scratch/test.parquet" --model-dir /data/models/gemma-4-31B-it \
  --output "$scratch/samples.json"
PYTHONFAULTHANDLER=1 bash kernels/attention_prefill/run_serving_compare.sh \
  "$scratch/run" compiled pvacc_q2048 candidate-first "$scratch/samples.json"
```

复跑会产生新的请求 ID、cache salt、时间戳和现场测量。数据版本和分词器锁定用于重建输入窗口；历史服务器响应仍以原件和其散列为准。
