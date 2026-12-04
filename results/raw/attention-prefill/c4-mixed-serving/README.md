# 四请求混合批次的服务原件

四张 C500 运行 Gemma 4 31B BF16 TP4。对照为已采用的 `window_stage1_q2048`，候选为加了三类混合批次的 `mixed_window_stage1_q2048`。两边先后启动，编译模式和图捕获尺寸一致。每卡显式分配 36 GiB KV，服务前后均为 58,982 个块、零抢占。性能测试共 32 个请求，分别为每臂四条预热和十二条正式请求。四路输入均为 8,192 token，输出 128 token，不同请求各用一次新缓存盐。两臂整波中位耗时为 55.031、49.672 秒，16 对 token ID 和文本全部一致。[服务报告](../../../reports/mixed-window-attention.md) · [复算结果](../../../processed/c4-mixed-serving.json)

正式计时结束后才挂载观测器。八道固定问答同为 7/8，全部输出和 220 个参考分数一致。四篇 4,096-token 自然文本窗口同时送入，1,024 个指定位置 NLL 和四段指定长度续写完全一致。四个 rank 各保存两臂的原始 host launch 记录。每臂每 rank 观察到 9 个 Prefill 步骤、540 个调用，200 个目标 H256 调用的编译键与单卡实验一致。每臂均保存进程、GPU 和端口释放回执。[逐位置分数与输出散列](natural-scores.json) · [单卡对应编译键与轨迹](../c4-mixed-micro/README.md)

[仓库原件包](attempt-records.tar.gz)保留冻结源码、启动和图捕获日志、全部合成性能请求及 SSE 逐行时间、服务状态回执、KV 快照、固定 QA、受观测质量波的 RPC 和逐卡调用。完整传回包留有自然文本的原始请求与响应。归档前已从这些原件重算长文分数和输出散列，仓库包提供对应的标量和散列，文件清单列出完整包及原件的 SHA-256。[归档清单](archive-manifest.json)

在仓库根用 Python 3.12 或更高版本运行下列命令。复算器验证原始流、容量、完整性、质量统计和实际编译键。自然文本的评分在仓库包中由发布的逐位置标量和输出散列复算。[复算程序](replay.py)

```bash
python3 results/raw/attention-prefill/c4-mixed-serving/replay.py --output /tmp/c4-mixed-serving.json
cmp results/processed/c4-mixed-serving.json /tmp/c4-mixed-serving.json
```
