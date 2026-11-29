# Q2048 全局注意力的 PV 累加实测

31B TP4 的单个全局注意力层在 C500 上处理 8 个 query head、1 个 KV head，每头宽度为 512。对照为 `blockm32_q2048`。两臂在测量形状上均使用 M32、Q4、KV tile16、4 个 warps、1 个 stage；候选将重新缩放后的 FP32 输出直接作为 PV 矩阵乘的初值。性能数据来自单卡同输入对照。[编译前的推导及其舍入反例](../pv-acc-analysis/README.md)

## 性能与数值

9 个冒烟用例和 3 个长形状全部通过。表中固定 Q=2,048，事件耗时为均衡 AB/BA 的 8 轮中位数，每轮每臂调用 3 次。Kineto 单独采一条设备 kernel。BF16 不同元素数按 8,388,608 个输出逐一比较，所有位置也与 CPU FP32 oracle 比较。[逐轮原始数据、绝对误差分位数与设备记录](long.json)

| KV token | M32 / PV 事件 ms | 事件加速比 | M32 / PV Kineto ms | 两臂不同元素数 | 两臂最大绝对差 |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 31.461 / 19.878 | 1.583× | 31.535 / 19.984 | 3,470 | 0.001953125 |
| 8,192 | 198.693 / 124.968 | 1.590× | 198.799 / 124.615 | 14,642 | 0.0009765625 |
| 32,768 | 870.739 / 549.119 | 1.586× | 870.248 / 549.075 | 39,894 | 0.00048828125 |

32K 时相对 FP32 的 L2 误差从 0.002238746 变为 0.002238767，绝对误差 P99.9 从 0.000142826 变为 0.000142843，最大绝对误差均为 0.000528067。定向相消输入有 7,168 个 BF16 元素发生变化，仍通过完整数值检查。7 个回退用例覆盖 256 维滑窗、短尾、混排、小物理页与两种 decode，均逐元素精确相同。端到端推理需另验证真实长输入的延迟、生成答案和 teacher-forced 对数概率。[冒烟用例与误差](smoke.json) · [逐臂参数、元素数与资源复核](verification.json)

## 编译后的数据流

两份真实编译产物的 TTGIR 显示，原 PV 点积的第三个参数是零常量，输出还要通过整块 `math.fma`。新参数来自 `arith.mulf(old_acc, alpha)`，PV 输出直接传给循环的 `scf.yield`。两份 LLVM IR 都有 64 个静态 MMA 调用，其中零初值调用由 33 处降为 1 处。两臂实测动态共享内存都是 65,536 字节；ELF 与驱动给出的每线程静态私有内存从 1,164 降至 1,072 字节。本轮未采动态 spill 次数或物理显存流量。[实际 IR、LLVM 及 ELF 摘录和 SHA](dataflow.json) · [完整编译产物](compiled-cache.tar.gz)

## 运行记录

源码提交为 `d74db2aec6682dc403e9ffd43ed8479f2a305788`。首次复用 SSH 会话出现 `SSH session not active`，远端命令尚未分发。重新连接后确认提交与工作区、四卡进程为空，再运行以下命令。GPU0 已释放，整次退出码为 0。[退出后的显存与进程](after.txt)

```bash
cd /data/MetaX-InferLab/repo
base=$(mktemp -d /data/MetaX-InferLab/runs/attention-pvacc-XXXXXX)
CUDA_VISIBLE_DEVICES=0 bash kernels/attention_prefill/run_benchmark.sh "$base/run" 32 pvacc_q2048 smoke-long
```

`attempt.tar.gz` 收录 driver、commit、13 份冻结源码及哈希、两个生成模块、逐步命令、标准输出和错误、退出码、逐 case 设备 trace，以及将实测 compiled_hash 映射到 Triton 缓存的 `collect-pv-cache.py`。归档 SHA-256 为 `8407ac272737117dd904eccf5d760d7ce47a9625d867b8b6f9d9d2af253426b5`。[完整运行原件](attempt.tar.gz)
