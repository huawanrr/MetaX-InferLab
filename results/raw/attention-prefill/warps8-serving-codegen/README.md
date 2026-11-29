# 31B 四卡服务实际运行的 8-warps 内核

Gemma 4 31B BF16 TP4 服务长文请求的 H512 全局层实际命中编译散列 `5f85404e…`。它与单卡微基准的 `78ad1c37…` 有不同的缓存键，但两份编译产物中的 xcore1000 目标 ELF 全部 **54,792 字节**逐字节相同。代码段长 42,456 字节，SHA-256 为 `f8406472a95e7a8e610ae411783a21e099f220d8267493ee50c699f2028a581e`。[可复核摘要](summary.json) · [单卡编译证据](../warps8-codegen/README.md)

四篇 4,096-token 长文分别在每个 TP rank 留下 120 次 Attention 调用。每篇每卡经历两个 Q=2,048 的调度块，KV 长度从 2,048 增至 4,096；每块都包含同一组 10 个全局层和 50 个窗口层。16 个 rank 回执总共包含 320 次 H512 和 1,600 次 H256 调用，每次 `num_seqs=1`。这是候选臂在性能测量结束后、为长文质量验证挂载的观测器记录。[实际源码、各文档与各 rank 的回执映射](summary.json)

| 层 | 真实服务 compiled hash | warps / stages | 动态共享内存 | ELF 每线程静态私有存储 |
|---|---|---:|---:|---:|
| H512 全局 | `5f85404e348e4b0cb023a0db5871999302b2a54aac5a229b4169369eb0d54bb9` | 8 / 1 | 65,536 B | 1,108 B |
| H256 滑动窗口 | `0f5c289a5bbc89c17231815cc51846f191d2c6201349da6536b189bd4629bca0` | 4 / 3 | 58,368 B | 2,244 B |

H512 的 IR 保留了一处能观察到的签名差异。TTGIR 去掉源码定位后共有 297 行，仅 `softcap` 形参从微基准的 `f32` 变为服务的 `i32` 并带有可被 16 整除的属性。LLVM IR 去掉临时 ModuleID 后共有 5,438 行，也仅这一形参从 `float` 变为 `i32`。两侧在函数体均未引用它。外层 mcfatbin 有字节差异，实际 xcore1000 ELF 的代码、只读数据和资源记录完全相同。H256 的编译散列与目标 ELF 也与此前窄版 M32 服务的 H256 记录相同。[此前服务编译原件](../runtime-analysis/README.md)

## 复核

归档保留本次服务的 16 份逐调用 JSONL、四个 rank 的启动来源、长文请求编号映射，以及按两份实测散列取回的元数据、TTGIR、LLVM IR 和 mcfatbin。两份特化均选自本次查询的同一 AOT 缓存路径下的 rank 0，对应 rank 0–3 各自目录中 mcfatbin 的 SHA-256 也已逐项校验并随包保存。单卡比较对象来自既有微基准归档。[服务原件](serving-artifacts.tar.gz) · [单卡原件](../micro-warps8-q2048/compiled-cache.tar.gz)

在仓库根目录运行以下命令，可重新从 JSONL 对齐请求与启动来源、重算编译指纹、定位 IR 差异及比较目标二进制。脚本使用 Python 和可用的 MessagePack 解码器（独立 `msgpack` 或 pip 自带版本）。

```bash
python results/raw/attention-prefill/warps8-serving-codegen/verify.py
```
