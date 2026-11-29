# 31B 四卡服务实际运行的滑窗 Attention 指令

Gemma 4 31B BF16 的四个 TP rank 都实际执行了新滑窗核。保持 4 warps，将 H256 全块 Prefill 的 `num_stages` 从 3 改为 1 后，xcore1000 目标代码段从 73,656 字节缩短到 31,104 字节，每个线程块的动态共享内存从 58,368 字节降到 25,600 字节。两臂的 H256 产物各自与同配置单卡微基准的整个 mcfatbin 字节一致。端到端延迟和质量由独立服务 A/B 实测。[逐 rank 的指令比较](summary.json) · [服务请求、耗时与质量原件](../serving-window-stage1/README.md)

| 服务中的层与分组 | 实际编译键前缀 | warps / stages | 动态共享内存 | xcore1000 `.text` | 与对应单卡微基准比较 |
|---|---|---:|---:|---:|---|
| H256 滑窗，对照 | `0f5c289a` | 4 / 3 | 58,368 B | 73,656 B | 编译键、容器和指令相同 |
| H256 滑窗，候选 | `6ba20d8b` | 4 / 1 | 25,600 B | 31,104 B | 编译键、容器和指令相同 |
| H512 全局，两臂 | `5f85404e` | 8 / 1 | 65,536 B | 42,456 B | 微基准键为 `78ad1c37`，容器散列不同，目标 ELF 和指令相同 |

每个实验臂读取相同的四个 4,096-token 文章窗口，样本编号为 0、5、9、14。每个窗口在每个 rank 触发两个 Q=2,048 的 Prefill 块，KV 长度分别为 2,048、4,096。每块包含 50 个 H256 滑窗层与 10 个 H512 全局层，两臂各有 1,600 次滑窗及 320 次全局调用。32 份 worker JSONL 与客户端保存的副本逐字节一致。此处的观测发生在性能计时结束之后，原件只覆盖这四篇文章中观测到的调用。[长文调用与请求来源](../serving-window-stage1/) · [各样本与 rank 的 SHA-256](export-manifest.json)

## 产物如何对应到实际服务

导出器先确认两臂均已释放设备，再从每臂四个 worker 的启动原件取得 rank、PID 和源码散列。每个 PID 的服务日志直接给出加载的 AOT 模型路径。复核时从该路径下本 rank 的 `inductor_cache/triton` 子目录，按长文原始 launch 记录的编译键定位产物，再核对文件元数据中的 hash、warps、stages 与共享内存。两臂共享 AOT 上级目录，窗口核的实际编译键由各自的请求回执区分。[路径和来源清单](export-manifest.json) · [成功导出记录](collect-v2.log)

公开包保存 16 份按实验臂、rank 和头维度定位的完整缓存组，包括元数据、源文本、TTIR、TTGIR、MLIR、LLVM IR、mcfatbin 和独立提取的目标指令段。另附已从原单卡归档核对的两份 H256 微基准容器，H512 微基准复用仓库原始包。公开包为 2,839,237 字节，私有完整下载包为 2,882,742 字节，两者的完整 SHA-256 均在收集记录中。这些编译产物可以证实布局与可执行指令变化。动态访存流量和停顿周期仍需硬件计数器测量。[公开编译产物](runtime-codegen.tar.gz) · [原始包大小和散列](acquisition.json) · [H512 微基准原包](../micro-warps8-q2048/compiled-cache.tar.gz)

## 复核与导出记录

在仓库根目录运行以下命令。复核器仅使用 Python 标准库，逐一重算真实 launch、启动日志与各编译成员的 SHA-256，再对两臂和两种微基准做指令字节比较。[复核器](verify.py) · [原始微基准对比输出](export-compare.json)

```bash
python results/raw/attention-prefill/window-stage1-serving-codegen/verify.py
```

首次导出在基线端试读 `doc-1/rank-0.jsonl.gz` 时收到 `FileNotFoundError`。第 2 篇的实际编号为 5。v2 改从每臂冻结的 `samples.json.gz` 读取样本编号，核对目录全集后与请求标签逐一配对，在新的 `stage1-aot-export-v2` 目录成功保存 16 份产物。服务本身在首次导出前已完成，修复过程没有再次占用 GPU。[首次脚本](window_service_cache_v1.py) · [实际失败日志](collect-v1-error.log) · [修复后的导出器](window_service_cache.py)
