# 31B Mooncake 四并发下的滑窗 Prefill

四张 C500 上，每波同时发出四条 8,192 输入、128 输出的请求。沿用 Prefill 端 H256 滑窗的 stage 1 候选后，**每波四条请求中最慢的首 token 延迟**取三波中位数，由 **87.973 秒降至 71.293 秒（−18.96%）**。整波从 **99.732 秒降至 83.061 秒（−16.72%）**，产出吞吐从 **5.134 增至 6.164 token/s（+20.07%）**。三波末次交接均提前，12 对正式续写的 token ID 和完成原因逐项一致。[复算结果](../processed/pd-window-stage1-c4.json)

## 同一次发车，四次交接

延用 Gemma 4 31B IT BF16 eager、Mooncake TCP 和原版代理。GPU 0、1 运行 TP2 Prefill，GPU 2、3 运行 TP2 Decode。每卡 KV 预算 23 GiB，分块预算 2,048，最大并发序列数 4。两臂直接使用上轮的兼容模块与 stage 1 候选，仅候选的 Prefill 加载 1-stage 守卫。测试将客户端并发从 1 改为 4，每条仍输入 8,192、输出 128。[单并发设置和守卫](pd-window-stage1.md)

基线和候选各一次启动。每组先预热一波，再跑三波正式请求。每波四个线程共享发车屏障，四条都结束后才进入下一波。热身和正式波的 slot 0 复用单并发相应波次的完整输入，其余三槽各有确定的输入。两臂按同一波次与槽位比较 token ID，每条独立加盐。第 1–4 次交接与响应则按实际时刻排列。[四并发客户端](../../distributed/pd/window_stage1_c4.py)

每条 SSE completion ID 可直接推得 Mooncake `xfer-` 散列。对两个生产 rank 各取最后一条覆盖该散列的成功发送，再取较晚者作为交接点。一个原生事件可同时覆盖多个请求，关联到这些请求时共享其时间，整波字节数和事件耗时各只计一次。每条 Decode 的 KV 来源由排他的整波 Prometheus 增量及四个独立回包的 usage 推得，发送事件与 SSE 请求则按散列直接对应。

## 客户端实际等了多久

表中逐波指标取三个正式波次的中位数。最慢 TTFT 按各请求自身发出到首 token 到达的时间取最大值。共同发车到最后首 token、四次交接和整波耗时采用同一个屏障起点。产出吞吐按每波 512 个输出 token 除以整波用时。逐请求将首末 token 的时差除以 127 得到 TPOT，每臂取 12 条正式请求的 P50。ITL P99 从单 token SSE 的可见间隔计算。[逐波记录与指标](../processed/pd-window-stage1-c4.json)

| 指标 | 基线 | Prefill stage 1 |
| --- | ---: | ---: |
| 每波最慢 TTFT | 87.973 s | 71.293 s |
| 同时发车至最后首 token | 87.976 s | 71.294 s |
| 最后一个请求完成双 rank 交接 | 87.864 s | 71.185 s |
| 四条流全部结束 | 99.732 s | 83.061 s |
| 整波产出吞吐 | 5.134 token/s | 6.164 token/s |
| 请求 TTFT P50 | 55.116 s | 44.623 s |
| 请求 TPOT P50 | 92.595 ms | 92.650 ms |
| 客户端 ITL P99 | 94.741 ms | 93.946 ms |

| 正式波次 | 最慢 TTFT（s） | 第 1–4 次 P 交接（s） | 第 1–4 条响应结束（s） |
| --- | ---: | --- | --- |
| 基线 1 | 88.061 | 22.028 / 44.062 / 66.056 / 87.952 | 34.042 / 55.951 / 77.926 / 99.816 |
| 候选 1 | 71.376 | 17.816 / 35.670 / 53.527 / 71.270 | 29.692 / 47.543 / 65.403 / 83.142 |
| 基线 2 | 87.966 | 22.076 / 43.993 / 65.966 / 87.860 | 34.012 / 55.863 / 77.890 / 99.722 |
| 候选 2 | 71.293 | 17.828 / 35.587 / 53.436 / 71.185 | 29.705 / 47.454 / 65.304 / 83.061 |
| 基线 3 | 87.973 | 22.037 / 43.950 / 65.953 / 87.864 | 33.906 / 55.813 / 77.835 / 99.732 |
| 候选 3 | 71.233 | 17.846 / 35.599 / 53.365 / 71.126 | 29.734 / 47.497 / 65.244 / 83.003 |

三波中四条 HTTP 请求的发出时间跨度，基线为 2.543–2.605 ms，候选为 2.393–2.446 ms。屏障释放到最晚发出至多为 2.631 ms 和 2.475 ms。两臂的四条 HTTP 请求同时在途，客户端可见的输出区间依次出现。上一条最后一个 token 到下一条首 token 的间隔，基线为 10.079–10.251 秒，候选为 5.974–6.092 秒。

每条正式请求的两个生产 rank 各发送 754,974,720 B，四条合计 5.625 GiB。每波有八个成功原生事件，每个事件对应一个请求。按波核对，两个 rank 各自的描述符数均为 10,550、23,040、7,540，两臂逐对相同。单次生产 rank 发送事件 P50 从 46.503 ms 增至 68.868 ms。最后一次交接的中位时刻仍提前 16.679 秒，与最慢 TTFT 的改善幅度接近。每波 P 新算 32,768 个提示 token，D 的 32,768 个提示 token 全部来自外部 KV，两端零抢占、零失败。[原始计数及发送账本](../raw/pd/window-stage1-c4/evidence.tar.gz)

## 四个请求对应十六个 Prefill 步骤

两臂在全部计时与精度请求结束后，各用同形的四请求波记录两个 P rank。每个 rank 都执行了 16 个步骤，每步是一个 2,048-token 查询。KV 长度为 2,048、4,096、6,144、8,192，每种长度各出现四步。每个 rank 的 H256 目标与回退调用数是 800 和 0，另有 160 次 H512 调用。H256 的实际编译键 `a0d9eb66… → 3944c128…` 与上轮单卡和单并发一致，H512 编译键均为 `629a7d39…`。两臂 P、D 的 KV 容量均报告 312,732 token，D 两个 rank 的源码和启动参数一致。[后置观测与源码指纹](../raw/pd/window-stage1-c4/evidence.tar.gz)

12 对正式请求的 1,536 个生成 token、四对预热的 512 个位置、四对观测的 512 个位置与 finish 全部一致。两臂均回答 `6 × 7 = 42`。另外同时输入四篇冻结的 4,096-token WikiText 窗口，四对各 64 token 的贪心续写也逐位一致。从完整私有回包与脱敏公开包复算得到逐字节相同的汇总。[精度配对](../processed/pd-window-stage1-c4.json)

四并发配置达到三波最慢 TTFT 逐对改善、中位降幅至少 5%、三波末次交接均提前及整波中位耗时改善的门槛。两组正式服务按基线、候选各启动一次。采用 stage 1 作为本轮已测的 8,192 输入、128 输出、四并发配置基线。若继续观察 Decode 的批处理，可保留本轮 12 条正式输入和 seed，只将输出预算设为 512，同时核对客户端输出区间和 D 每步处理的单 token 查询数。两组结束后四卡与测试端口均已释放。

## 复现与复算

在仓库根目录和相同的 C500 镜像中，向运行器传入冻结的 WikiText 样本。可沿用单并发试验的样本生成入口。[样本生成命令](pd-window-stage1.md#复现与验算)

```bash
root=$(mktemp -d /data/MetaX-InferLab/runs/pd-window-c4-replay-XXXXXX)
source /opt/conda/etc/profile.d/conda.sh
conda activate base
samples="$root/wikitext-samples.json"
curl -fL 'https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet' \
  -o "$root/wikitext-test.parquet"
python3 kernels/attention_prefill/long_quality.py prepare --parquet "$root/wikitext-test.parquet" \
  --model-dir /data/models/gemma-4-31B-it --output "$samples"
bash distributed/pd/run_window_stage1.sh "$root/baseline" baseline "" "$samples" 4
proxy="$root/baseline/mooncake_connector_proxy.py"
bash distributed/pd/run_window_stage1.sh "$root/stage1" stage1 "$proxy" "$samples" 4
```

公开包保留启动与回收、逐波原始流式结果、计数器、发送账本和后置双 rank 调用。自然样本公开输入、输出的散列及长度，完整 token 私有原件留在运行目录。用 Python 3.12 或更新版本可直接复算公开包。

```bash
python3 distributed/pd/window_stage1_c4_replay.py \
  results/raw/pd/window-stage1-c4/evidence.tar.gz /tmp/pd-window-stage1-c4.json
```
