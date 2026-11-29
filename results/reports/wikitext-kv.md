# WikiText-2 参考续文在分块 Prefill 中的 KV 精度对照

在 16 篇不同文章的 2,048 个相同参考词元上，FP8 KV 的平均负对数似然比 BF16 高 **0.18905 nats/token**。这个差值对应所选窗口的困惑度增加 20.81%。两种 KV 格式在固定问答的 8 次自由生成中逐词元输出相同，但在给定自然文本前文时，对后续真实词元赋予的概率已有可测差异。[自然文本 BF16 得分](../raw/wikitext-kv/bf16/scores.json) · [自然文本 FP8 得分](../raw/wikitext-kv/fp8/scores.json) · [固定问答的逐词元对照](../raw/kv-dtype-serving/quality-comparison.json)

| 16 个窗口合计 | BF16 KV | FP8 E4M3 KV |
| --- | ---: | ---: |
| 计分词元 | 2,048 | 2,048 |
| 平均负对数似然，nats/token | 5.50038 | 5.68942 |
| 样本困惑度 | 244.7841 | 295.7233 |

逐位置比较，FP8 的负对数似然在 1,112 个位置上较高、936 个位置上较低；差值绝对值的中位数为 0.59456 nat。16 篇文章中有 10 篇的窗口均值升高，6 篇降低，逐篇差值范围为 −0.45533 至 +0.91445 nats/token。两臂在每个位置都看到了相同的参考前文。负对数似然取参考词元自然对数概率的负值，样本困惑度取全体计分位置平均负对数似然的指数。绝对值仅对应本次文章内部截取、无 BOS 的窗口和所用模型。全 WikiText-2 基准和逐步 decode 需要各自的评测协议。[16 篇的配对结果](../raw/wikitext-kv/comparison.json) · [配对计算程序](../../benchmarks/kv_cache/corpus/compare.py)

## 评测口径

同一台机器的 C500 GPU 0、1 顺序运行 Gemma-4-26B-A4B-it，使用 TP2、BF16 权重、eager 模式和 `TRITON_ATTN`。两次运行均为单请求、最大序列长度 512、每步最多 64 个词元，关闭前缀复用和异步调度，每个 worker 的 KV 预算固定为 512 MiB。两臂分别指定 `bfloat16` 和 `fp8_e4m3` KV。每个请求给出 256 个固定词元，取 HTTP `/v1/completions` 返回的原始参考词元对数概率。接口需要的一个生成词元不计分。[BF16 实机启动命令](../raw/wikitext-kv/bf16/server/command.sh) · [FP8 实机启动命令](../raw/wikitext-kv/fp8/server/command.sh)

原始数据取自 Salesforce 发布的 WikiText-2 raw test，revision 为 `b08601e04326c79dfdd32d625aee71d232d685c3`。数据卡列出 CC BY-SA 3.0 与 GFDL。准备程序校验 Parquet 的 SHA-256，值为 `5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91`。语料源自英文维基百科，由 Stephen Merity 等整理。[固定版本数据卡](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/README.md) · [原始研究](https://arxiv.org/abs/1609.07843)

从 test 的 4,358 行按一级标题划分文章，移除所有标题和空行，将去除首尾空白的正文段落用单个换行连接。用模型的 `tokenizer.json` 给整篇正文分词，保留其原始标点，不加 BOS 或聊天模板。共有 61 篇达到 256 词元。按其在数据集中的原有顺序分成 16 个等份，各选中点处的一篇，再用文章正文的 SHA-256 派生起点。每篇仅取一个连续的 256 词元窗口，前 128 个提供上下文，后 128 个计分。左右两臂复用同一份已分词输入，并检查服务回传的全部 256 个输入 ID。公开记录包括文章与窗口散列、行范围、起点和逐位置得分，复现时在临时目录重建文本输入。[确定性抽样程序](../../benchmarks/kv_cache/corpus/prepare.py) · [逐词元打分程序](../../benchmarks/kv_cache/corpus/score.py)

## 跨块历史从哪里读

调度器按请求记录每次前向的查询起止位置。两臂共 32 个请求，逐个核对得到四段无重算、无抢占的左闭右开区间 `[0,64)`、`[64,128)`、`[128,192)` 和 `[192,256)`。参考词元 `t` 的分布由查询位置 `t-1` 给出。因此，第一个计分词元（索引 128）使用第二块末尾的查询位置 127，最后一个计分词元使用第四块的位置 254。两者之间的每个计分查询均有至少一整块已经计算的历史。[BF16 调度记录](../raw/wikitext-kv/bf16/chunks.jsonl) · [FP8 调度记录](../raw/wikitext-kv/fp8/chunks.jsonl) · [调度观察器](../../benchmarks/kv_cache/corpus/corpus_scheduler.py)

实机安装的 `vllm_metax/v1/attention/backends/triton_attn.py` 在第 277 行将 MetaX 后端注册为 `TRITON_ATTN`。其解码器 self-attention 把分页 KV 的视图、序列长度和块表交给 `unified_attention`（第 712–726 行），缓存更新函数将 K/V 按 slot 存入缓存（第 812–854 行）。实机文件的 SHA-256 为 `5be22fc90e847b81526c0179daca68fe7b06a664b98a7aae57615c417d72817b`。由调度范围和后端路径可知，本实验测到的是分块 Prefill 内给定相同参考前文时的条件概率。自由生成质量另有固定问答试验。[固定问答与逐词元结果](kv-dtype-serving.md)

## 复现

从仓库根目录运行，准备阶段需要 `pyarrow` 与 `tokenizers`，实机使用模型随附的 `tokenizer.json`。原始 Parquet 与含词元 ID 的样本文件保存在临时目录。启动前按仓库 README 准备 C500 Triton attention override。

```bash
scratch=$(mktemp -d)
run=$(mktemp -d)
export PATH=/opt/conda/bin:$PATH
corpus=benchmarks/kv_cache/corpus
python "$corpus/prepare.py" --download --parquet "$scratch/test.parquet" \
  --model-dir /data/models/gemma-4-26B-A4B-it --output "$scratch/samples.json"
bash "$corpus/run.sh" all "$run" "$scratch/samples.json"
python "$corpus/compare.py" --bf16 "$run/bf16/scores.json" --fp8 "$run/fp8/scores.json"
```

在已有归档上复算指标只需 Python 标准库。命令默认打印结果，传入 `--out` 可创建新的 JSON 文件。

```bash
python benchmarks/kv_cache/corpus/compare.py \
  --bf16 results/raw/wikitext-kv/bf16/scores.json \
  --fp8 results/raw/wikitext-kv/fp8/scores.json
```
