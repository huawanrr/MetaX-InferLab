# 已采用 8-warps 全局注意力的四卡编译态采样

Gemma 4 31B BF16 在四张 C500 上以 TP4、compiled 模式处理一条 8,192-token 请求。在各卡的全部设备 kernel 活跃时间中，**H256 滑窗 Prefill 占 44.36%–46.37%，H512 全局 Prefill 占 38.13%–40.82%**。每个 rank 的四个 Prefill 块各自经过 50 个滑窗层和 10 个全局层。960 次实际调用都能由 worker 标记，经同进程同线程的普通 launch 和唯一 correlation，关联到指定设备的 `kernel_unified_attention`，并核对实际 grid、block 和共享内存。[独立复算及逐块结果](../../../processed/profile-compiled-warps8.json)

| TP rank | H256 Prefill 秒 / 占比 | H512 Prefill 秒 / 占比 | 图回放关联 kernel 秒 | 全部 kernel 活跃秒 |
|---|---:|---:|---:|---:|
| 0 | 4.653 / 44.76% | 3.991 / 38.39% | 0.062 | 10.395 |
| 1 | 4.822 / 46.37% | 4.245 / 40.82% | 0.066 | 10.399 |
| 2 | 4.631 / 44.51% | 3.970 / 38.16% | 0.065 | 10.403 |
| 3 | 4.614 / 44.36% | 3.966 / 38.13% | 0.066 | 10.401 |

表中每格按该 rank 的设备时间区间取并集，并行 stream 可以重叠。分母包括该卡所有设备 kernel；客户端等待时间和设备空闲时间不在其中。rank 0 的滑窗层随四个分块分别用 0.955、1.232、1.233、1.233 秒，后面三块近似持平；全局层分别用 0.275、0.756、1.239、1.721 秒，随上下文增长。每个 rank 均有一次主机图启动，其 correlation 对应 1,204 个设备 kernel；此次没有观察到单 token Decode 的逐层 Python 调用，不能将这批图事件全部归入某个 Attention 层。[完整四份 Kineto trace、调用记录与现场报告](attempt.tar.gz)

## 请求、容量与来源

先在没有挂载观测器的同一服务执行热身，再通过四 rank RPC 附着标记并采样。两次使用相同的 8,192 个输入 token 和不同的 cache salt，服务回显的输入完整一致，Prometheus 均记录 8,192 个本地计算 token、零前缀命中、零外部 KV。两次贪心输出的 token ID 都是 `[9338, 236761]`。每 rank 的显式 KV 预算为 36 GiB，前后均为 58,982 个块，抢占计数均为零。这是一次带观测的诊断请求；正式服务时延来自独立的无 profiler 对照。[正式服务对照](../serving-warps8-q2048/README.md)

服务源码提交为 `30642bd9f584f599258ebd5ff0e1dcdabd8db0e8`。四个 worker 的启动日志都指向 AOT 缓存 `39b2d483…`。用每次 launch 返回的编译散列读取该路径下的对应 rank 目录，各取得元数据、IR、源码和设备 bundle 等七个文件，共 56 个。H256 是 `0f5c289a…`，4 warps、3 stages；H512 是 `5f85404e…`，8 warps、1 stage。每个特化的四份 xcore1000 ELF 均逐字节一致，与先前长文质量请求观测到的目标二进制散列也相同。[按 rank 的启动与目标 ELF 哈希](../../../processed/profile-compiled-warps8.json) · [此前长文服务原件](../warps8-serving-codegen/README.md)

采样在首次导出编译文件前已经完成。第一次查询默认 `/root/.triton/cache` 遇到 `FileNotFoundError`；随后根据四份 worker 启动日志找到本次使用的 AOT 路径并补齐文件。包内 `compiler-cache-live-manifest.json` 对应这次实际加载的路径，`compiler-cache-manifest.json` 则保留按散列搜索多个缓存的结果。服务于 11:59:31 UTC 释放端口和全部四卡。[首次查询错误](acquisition/w8-profile-result.txt) · [AOT 路径定位](acquisition/w8-profile-aot.txt) · [文件导出](acquisition/w8-profile-cache-export.txt) · [最终归档](acquisition/w8-profile-complete-export.txt)

## 离线复算

原始包 SHA-256 为 `51bb6602f50bc4c732f21d63578ddfe6e140b8f18ceb079135c168855b67f7e2`，含 169 个文件。以下命令在仓库根目录运行。核验脚本只使用 Python 标准库，从原始 SSE、Prometheus、四份 Kineto、worker 回执及 AOT 文件独立生成摘要，并逐项对照现场报告。

```bash
raw=results/raw/attention-prefill/profile-compiled-warps8
tmp=$(mktemp -d)
tar -xzf "$raw/attempt.tar.gz" -C "$tmp"
python3 "$raw/verify.py" "$tmp/w8-compiled-profile-GzMMZr/run" --out "$tmp/summary.json"
cmp "$tmp/summary.json" results/processed/profile-compiled-warps8.json
```
