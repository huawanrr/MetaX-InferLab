# 四并发下，已有 stage 1 守卫覆盖了哪些 Prefill

本次在 `window_stage1_q2048` 已接受基线上，发送一波不挂观察器的热身请求，再发送一波挂观察器的诊断请求。每波四路并发，单路输入 8,192 token、贪心输出 128 token，使用相同四组固定输入和八个独立缓存盐。两波的四对输出 ID 与文本完全一致，共核对 512 个输出位置；每波 32,768 个输入 token 全部本地计算，缓存命中和外部 KV 均为零。[独立复算结果](../../../processed/c4-stage1-probe.json)

这是一次分派诊断。观察器只包围第二波，并首次读取各几何的 query 长度；其时延不能当作优化前后的性能对照。原始 host trace 也不包含 CUDA Graph 回放中的全部设备调用。

## 实际命中的形状

四个 rank 均记录到 17 个完整 Prefill 调度步骤。每一步包含同一组 60 层，其中 H256 滑窗层 50 个、H512 全局层 10 个。每个 rank 的 H256 共 850 次 launch：旧单请求守卫命中 200 次 stage 1，其余 650 次仍为 stage 3。

| 每种几何的首次 query 长度样本 | 总 Q | 每 rank 的 H256 launch | 当前 stage | 后续 mixed 守卫是否覆盖 |
|---|---:|---:|---:|---|
| `[2048]` | 2048 | 200 | 1 | 保留旧分支 |
| `[1, 2047]` | 2048 | 200 | 3 | 是 |
| `[1, 1, 2046]` | 2048 | 150 | 3 | 是 |
| `[1, 1, 1, 2045]` | 2048 | 150 | 3 | 是 |
| `[1, 4, 2043]` | 2048 | 50 | 3 | 否 |
| `[1, 1, 11, 2035]` | 2048 | 50 | 3 | 否 |
| `[1, 1, 1, 22]` | 25 | 50 | 3 | 否 |

表中长度只代表每个 `(num_seqs,total_q,max_q)` 的首次设备采样；后续相同几何的序列排列可以不同。后三类尾块保持原路径。后续候选只追加 `total_q=2048`、`2≤num_seqs≤4`、`max_q=2049−num_seqs` 的窄守卫，对应本次每 rank 的 500 次 H256 launch。[候选源码生成器](../../../../kernels/attention_prefill/mixed_prepare.py)

实际 H256 Q/out 为 BF16、`[total_q,8,256]`，stride 为 `[2048,256,1]`；K/V 为 `[58982,16,4,256]`，stride 为 `[32768,2048,512,1]`，storage offset 分别为 0、256。三类目标现用 4 warps、3 stages、58,368 B shared，compiled hash 为 `4b50cb704850aa8ceac69d16cdfdf5ad222187bca32d73250436da781141c52b`。Grid 第一维按源码计算为 `total_q // BLOCK_Q + num_seqs`；25-token 尾块分别得到 H256 的 `[7,4]` 与 H512 的 `[16,1]`。

两次 KV 快照均为每卡 36 GiB、58,982 blocks，抢占计数为零。成功诊断结束后服务正常释放，端口可用，四卡无残留进程。[正常释放原件](successful-release.json)

## 首次尝试与恢复记录

首次尝试在诊断请求前被主动中止：独立 CPU 栈检查发现新增 wrapper 没有向原观察器透传调用方的 `layer` 局部变量。修复后重新启动了上面的成功诊断。两个包冻结的 17 份来源文件中，仅 `concurrency_worker.py` 的 SHA 发生变化；内核源码始终相同。

首次常规 TERM 释放超过 35 秒。按恢复日志，随后核对 API server 的 PID、boot ID、start ticks，以及所属 session/pgid，通过 pidfd 回收七个自有进程。日志准确记录七次 TERM、六次 KILL；EngineCore 未出现在 KILL 列表中。恢复后的 `mx-smi` 显示无 GPU 进程。这次中止没有产生诊断请求样本，不能计为模型或 GPU 正确性失败。[主动中止原因](operator-stop.json) · [超时释放原件](initial-release.json) · [进程身份与实际 signal](operator-recovery.json) · [恢复后 GPU 状态](operator-after-process.txt)

## 原件与复算

两个完整小包均按传回时的字节原样保留。上面的释放和恢复日志是包内文件的逐字节副本，位置、大小与 SHA256 见[文件清单](artifact-manifest.json)。

| 完整原件 | 字节数 | SHA256 |
|---|---:|---|
| [成功诊断](c4-window-probe-fixed-3wXqia.tar.gz) | 423405 | `2dcdd1a8f317d4d16f65c7ab062c9ba7953164ae8b9fe4b5ac5d8ef5b1efeb43` |
| [主动中止的首次尝试](c4-window-probe-xkXVjE.tar.gz) | 72580 | `9a9539001cbc5f827f97bfbcf8718d8e321d144623f40f8f344e131f626cf70f` |

成功包的来源提交为 `9829e5d7ffa97284b5674fe120c98f14c48a5b0f`，已接受内核 SHA256 为 `26efa2bd6370bf968b51d69b90a5353b4fedd4df426a2b1bcb75308a5221275d`。包中保留八条原始 SSE、逐行到达时刻、请求 JSON、两波计数快照、begin/end/status RPC、四 rank 原始 JSONL、启动来源与实际命令。

[replay.py](replay.py) 只用 Python 标准库，直接读取 tar 成员，不执行或解包其中的代码。它重新解析八条 SSE、重新生成输入、核对独立盐与输出、按原始 launch 重组 60 层调度步骤，再检查源码、KV 快照、正常释放和初次恢复记录。在仓库根目录运行：

```bash
python3 results/raw/attention-prefill/c4-stage1-probe/replay.py --output /tmp/c4-stage1-probe-replay.json
cmp results/processed/c4-stage1-probe.json /tmp/c4-stage1-probe-replay.json
```

Windows 下将 `python3` 换成 `py -3`，并给 `--output` 指定自己的临时文件路径即可；所得 JSON 与[仓库复算结果](../../../processed/c4-stage1-probe.json)一致。
