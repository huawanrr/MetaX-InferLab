# 31B Mooncake 分离部署的滑窗 Prefill

四张 C500 的 2P2D 服务把 Prefill 端目标 H256 滑窗内核从 3 个流水级改为 1 个后，8,192 输入、128 输出、单并发的三轮对照中，首 token 中位延迟从 **22.060 秒降至 17.877 秒（−18.96%）**，整条请求从 **34.026 秒降至 29.647 秒（−12.87%）**。三对正式输出和远端 KV 账本均通过复核。[独立复算](../processed/pd-window-stage1.json)

## 一条 8K 请求经过的内核

四张 C500 运行 Gemma 4 31B IT BF16。GPU 0、1 是 TP2 Prefill，GPU 2、3 是 TP2 Decode。两端都用 eager Triton Attention，原版 Mooncake 代理将同一条请求分发给两侧，连接器以 TCP 模式工作。Prefill 每次最多处理 2,048 个 token。权重沿用已冻结的 `842da379…` revision。[权重清单](../../configs/models/verified-files.json) · [代理启动入口](../../scripts/start_pd.sh)

先用一条独立的 8,192 输入、2 输出请求记录两个生产 rank。每个 rank 都经历四个完整 Prefill 分块，KV 长度依次为 2,048、4,096、6,144、8,192。每步经过 50 个 H256 滑窗层和 10 个 H512 全局层。客户端回包齐全，两个生产 rank 各成功发送 754,974,720 B、90 个描述符。Decode 的外部 KV 增量为 8,192，本地提示计算为零。这次请求使用自动 KV 预算，覆盖冷编译和逐调用采样。

| 单个 H256 滑窗分块 | P 的两个 rank 实测 |
| --- | --- |
| Query 和 Output | `[2048, 16, 256]`，stride `(4096, 256, 1)` |
| KV 页 | 每 rank 8 个 KV head，每页 16 token，HND 交错布局，K/V stride `(65536, 512, 8192, 1)`，V 偏移 256 |
| 窗口和页表 | 因果滑窗 1,024，页表 stride `(2080, 1)` |
| Launch | grid `(257, 8)`，BLOCK_M 16、BLOCK_Q 8、TILE_SIZE 32，4 warps、3 stages |

每个 KV head 对应两个 Q head，`BLOCK_M=16` 因此可处理 8 个查询位置。主机按 `2048 // 8 + 1` 给出 grid 的查询块上界。候选保留这组 launch 参数，只将符合实测形状的 P 端 BF16 2D 滑窗流水级改成 1。守卫核对序列数、Q/K 长度、stride、页长、窗口及其他 launch 条件。运行器给候选 P 进程指定私有 attention 模块，D 端使用基线模块。[守卫与模块生成器](../../distributed/pd/window_stage1_prepare.py)

## 单卡复现 TP2 形状

单卡用合成 Q/K/V 和重排的物理页复现真实 stride 及编译键。每个用例先核对数值，再做三轮交错 GPU event 计时。四种目标形状的耗时降低 **43.12%–43.49%**，例如 KV 长度 8,192 时由 **51.810 降至 29.277 ms**。编译键从 `a0d9eb66…` 变为 `3944c128…`，每线程块动态共享内存从 58,368 B 降至 25,600 B。

`Q=2047` 尾块、完整 Q 搭配未纳入守卫的 `K=8191`、H512 全局 Attention 都保留原编译键。七个用例的 67,104,768 个 BF16 输出位置逐位一致，与独立 CPU FP32 参考的相对 L2 误差最高为 0.002219。[微测入口](../../kernels/attention_prefill/window_stage1_pd_micro.py)

## 三对正式请求

两臂使用相同的代理、GPU 绑定、eager 配置和每卡 23 GiB KV 预算。Prefill、Decode 分别报告 312,732 个 token 的 KV 容量，Prefill 每个 rank 的物理页池均为 18,841 页。基线和候选各启动一次，顺序为基线、候选。每组先跑一次预热，再跑三次正式请求。每对使用同样的输入 token 和 seed，每条请求独立加盐。调用观测安排在性能和质量请求完成之后。[启动命令和原始记录](../raw/pd/window-stage1/evidence.tar.gz)

| 三轮正式请求 | 基线 | Prefill stage 1 | 变化 |
| --- | ---: | ---: | ---: |
| 首 token 中位延迟 | 22.060 s | 17.877 s | −18.96% |
| 整条 HTTP 请求中位耗时 | 34.026 s | 29.647 s | −12.87% |
| 单请求整波中位耗时 | 34.026 s | 29.647 s | −12.87% |
| 最后一个 P rank 发送成功 | 21.944 s | 17.763 s | −19.05% |
| 每条请求的平均后续 token 间隔中位数 | 94.075 ms | 92.569 ms | −1.60% |
| 后续单 token 事件间隔 P50 | 94.174 ms | 92.759 ms | −1.50% |
| 产出吞吐 | 3.762 token/s | 4.317 token/s | +14.77% |

| 正式请求 | 首 token 基线 → 候选 | 整条请求基线 → 候选 | P 交接基线 → 候选 |
| --- | ---: | ---: | ---: |
| 1 | 22.060 → 17.870 s | 33.822 → 29.626 s | 21.944 → 17.759 s |
| 2 | 22.059 → 17.877 s | 34.040 → 29.776 s | 21.938 → 17.763 s |
| 3 | 22.078 → 17.892 s | 34.026 → 29.647 s | 21.965 → 17.779 s |

首 token 从发起 HTTP 请求计到首个带 token 的 SSE 事件，整条 HTTP 请求计到流结束。整波覆盖同一条请求的客户端处理，吞吐取每波 128 个输出 token 除以其耗时，再取三轮中位数。P 交接从客户端启动该波计到两个生产 rank 中较晚的成功发送事件。首 token 中位延迟缩短 4.183 秒，P 交接中位耗时缩短 4.181 秒。生产端单次发送事件 P50 为 21.860 → 21.781 ms。[逐轮数据与计时口径](../processed/pd-window-stage1.json)

每条正式请求和每条后置观测请求的两个 P rank 各发送 754,974,720 B、200 个描述符，两臂一致。复算用原代理的 SSE completion ID 核对两 rank 各自的 `xfer-` 请求散列。D 每条请求取得 8,192 个外部提示 token，本地计算与本地前缀命中各为零。正式范围内两端抢占与请求失败增量为零，日志及连接器事件均通过核验。两臂的额外 8K、2 输出观测各记录每个 P rank 的 200 个 H256 目标调用和 40 个 H512 调用，目标编译键与单卡相符。D 的两 rank 加载同一份基线源码。[传输、调用及进程证据](../raw/pd/window-stage1/evidence.tar.gz)

三对正式请求的 384 个输出 token ID、预热的一对 128 个位置和各自的 finish 均一致。两臂的算术探针都回答 `42`。另通过原代理输入一篇 WikiText-2 文章的固定 4,096-token 窗口，64 个贪心续写 token 与 finish 逐项一致。完整自然请求在私有原件上逐 token 配对，公开包的散列复算得到同一份汇总。[质量结果](../processed/pd-window-stage1.json)

第一次基线跑完预热和三条性能请求后，驱动因自然样本模块的 Python 导入路径退出。修正路径并在预热前验证样本后，重新启动完整基线。正式表来自这次完整基线和紧随其后的候选。结果覆盖当前固定的 8K 单并发与一次 A→B 启动顺序。实测结束后，两臂均释放 API 与 bootstrap 端口，四张 GPU 的进程表为空。[首次退出与回收记录](../raw/pd/window-stage1/evidence.tar.gz)

采用 stage 1 作为已测的 31B BF16、eager、2P2D、8,192 输入、128 输出、单并发配置基线。后续对照可只将并发调至 4，记录四条请求的 P 交接、最晚首 token 和单序列守卫的命中次数。

## 复现与验算

公开归档保存了三次部署的启动记录、代理与两端日志、原始计时、计数器、双 rank 调用、微测和编译元数据。自然续写的完整 token 原件留在实验机，公开归档保留输入输出散列、长度和请求账本。[公开原件](../raw/pd/window-stage1/evidence.tar.gz) · [复算结果](../processed/pd-window-stage1.json)

在仓库根目录用 Python 3.12 或更新版本复算公开证据。

```bash
python3 distributed/pd/window_stage1_replay.py \
  results/raw/pd/window-stage1/evidence.tar.gz /tmp/pd-window-stage1-replay.json
```

在相同 C500 镜像运行两次完整服务。样本可从固定 revision 的 WikiText-2 测试集生成，生成器会校验 parquet 和 Gemma tokenizer 的散列。

```bash
root=$(mktemp -d /data/MetaX-InferLab/runs/pd-window-replay-XXXXXX)
source /opt/conda/etc/profile.d/conda.sh
conda activate base
curl -fL 'https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet' \
  -o "$root/wikitext-test.parquet"
python3 kernels/attention_prefill/long_quality.py prepare --parquet "$root/wikitext-test.parquet" \
  --model-dir /data/models/gemma-4-31B-it --output "$root/wikitext-samples.json"
bash distributed/pd/run_window_stage1.sh "$root/diagnostic" diagnostic
proxy="$root/diagnostic/mooncake_connector_proxy.py"
bash distributed/pd/run_window_stage1.sh "$root/baseline" baseline "$proxy" "$root/wikitext-samples.json"
bash distributed/pd/run_window_stage1.sh "$root/stage1" stage1 "$proxy" "$root/wikitext-samples.json"
```

复测单卡结果时，在四卡服务退出后从同一套 MACA 环境启动微测。

```bash
export MACA_PATH=/opt/maca MACA_CLANG_PATH=/opt/maca/mxgpu_llvm/bin
export PATH="$MACA_CLANG_PATH:/opt/mxdriver/bin:$PATH"
export LD_LIBRARY_PATH="$MACA_PATH/lib:/opt/mxdriver/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="/opt/mxdriver/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
CUDA_VISIBLE_DEVICES=0 VLLM_KV_CACHE_LAYOUT=HND TRITON_CACHE_DIR="$root/micro-cache" \
  python3 kernels/attention_prefill/window_stage1_pd_micro.py \
  --control "$root/diagnostic/compatibility" --output "$root/micro"
```
