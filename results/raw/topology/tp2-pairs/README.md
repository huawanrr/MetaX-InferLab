# 31B TP2 四组物理卡对照原件

提交 `db186f0d07fa6db96b7ce9aa83bbb1a2affbbaef` 按有向 `CUDA_VISIBLE_DEVICES` 顺序运行 01、03、21、23。01 与 23 为 NODE，03 与 21 为 SYS。每个卡对运行一个模型实例，顺序测 512 和 8,192 个输入 token，每次生成 128 个、并发为 1。每个长度预热一次后正式测三次。32 个真实请求共 24 个正式样本，各请求使用独立 cache salt，同形状同轮的四个输入逐 token 对齐。

[完整原件包](attempt.tar.gz) 收录每条请求的 JSON、原始 SSE、逐行到达时间、服务端计数器、固定八题、启动与设备回收、rank 的 PCI 与内存归属、线程亲和、完整冻结源码和独立集合通信原始样本。共有 377 个文件，包 SHA-256 为 `6a1c51dc6b8453d1900770cd3a03134f5e9387be4f886a75f7fdf755470d1bc8`。[成员 SHA-256 映射](artifact-manifest.json) · [现场客户端比较](comparison.json) · [独立复算结果](independent-replay.json) · [跨实验汇总](../../../processed/tp2-topology.json)

在仓库根目录运行下列命令可复算整份独立检查。TTFT 取首个生成 token 抵达时间，TPOT 仅在每个 token 独立抵达时计算。端到端墙钟使用收到 `[DONE]` 后另采的单调时钟值，另存的 `done_arrival_ms` 可从 SSE 时间戳独立得到。卡对间输出变化会保留首个分叉位置和有效计时。

```bash
p=results/raw/topology/tp2-pairs
tmp=$(mktemp -d)
python3 "$p/verify.py" "$p/attempt.tar.gz" --output "$tmp/replay.json"
cmp "$p/independent-replay.json" "$tmp/replay.json"
```

每类结果先算两个物理卡对各自的三次中位数，再对两个中位数取算术平均。也可以按重复号先求一组 SYS 与一组 NODE 的差，再取三次差值的中位数。每个卡对仅启动一次，固定顺序可以平衡两类的平均位置，无法消除所有时序或设备差异。CPU 和内存采用同一继承策略，实际线程亲和、两个 NUMA 节点驻留页数存于各卡对的 observation-before / after 文件中。独立 BF16 AllReduce 用每次最慢 rank 的同步耗时，与整模型 TPOT 采用各自的计时口径。

独立[运行时审计](runtime-audit.json)还核对了相同命令下的实际差异：01 首次构建编译缓存、KV 18201 块，后三臂复用缓存、KV 19141 块；64 份计时前后快照均无抢占。每个 worker 的 6 个辅助线程允许范围限于本卡 NUMA 节点，主线程允许使用 CPU 0–127，主机内存并未全部本地化。[结果及解释范围](../../../reports/tp2-topology.md)

在上述复算命令之后，可继续核对冻结源码、进程映射、原始 NUMA 页、启动日志和设备回收：

```bash
tar -xzf "$p/attempt.tar.gz" -C "$tmp"
python3 "$p/runtime-verify.py" "$tmp/tp2-topology-47oKJg/run" --out "$tmp/runtime.json"
cmp "$p/runtime-audit.json" "$tmp/runtime.json"
```
