# TP2 卡对与 NUMA 映射

在四张空闲 C500 上串行比较物理卡对 `0,1 → 0,3 → 2,1 → 2,3`。当前机器中，首尾是 NODE，中间两组是 SYS；两类使用相同的 rank 0 物理卡集合和 rank 1 物理卡集合。运行前重新检查实际拓扑。

```bash
cd /data/MetaX-InferLab/repo
scratch=$(mktemp -d /data/MetaX-InferLab/runs/tp2-topology-XXXXXX)
bash benchmarks/topology/run_tp2_pairs.sh "$scratch/run" > "$scratch/driver.log" 2>&1
```

服务固定 Gemma 4 31B IT、BF16、TP2、TRITON_ATTN、兼容 tile16/stage1 源码，最大上下文 8448、最大序列数 4、Prefill 预算 2048、显存比例 0.85、文本模式。compiled 使用 mode 3、FULL_AND_PIECEWISE，捕获大小为 1、2、4。四组均从同一个未修改提交运行。准备脚本同时生成 tile32 候选，但本实验仅加载 baseline。此前 TP4 的 M32/8-warps 守卫不覆盖 TP2 的 16 Q / 2 KV 全局头形状，因此不混入这一变量。

每组测 512 和 8192 输入，各生成 128 token、并发 1；每种长度预热一次，再正式测三次。四组使用相同提示 token、请求 seed 和采样配置，每条请求用独立 cache salt。保存完整 SSE、逐行到达时间、请求和前后 Prometheus；正式汇总排除预热，并从原始流重放、核对本地计算量和输出 token。TPOT 只在所有输出块都包含一个 token 时报告。

另在服务启动前用四个独立两 rank WORLD 进程组测 BF16 All-Reduce，消息大小为每 rank 11、256、5376、21504 KiB，每个尺寸三轮，每轮预热 5 次、正式 20 次。5376/21504 KiB 对应 512/2048 个 5376 维 BF16 隐藏状态；11 KiB 只是单 token 的近似尺寸。这些不是从模型 trace 提取的真实通信调用形状。微基准包含调用与设备同步，取两 rank 的较慢主机时间，不能直接当作模型通信占比。

本实验继承系统 CPU 和内存策略，不主动绑定 NUMA。就绪后和性能测量后记录两个实际 worker 的 PID、物理卡、PCI 地址、全部线程允许范围和最后 CPU、每进程 NUMA 页分布及原始 `numa_maps`。共享主机页不能跨 PID 简单相加。固定八题在性能结束后独立检查。

每个卡对只有一次服务启动，三次请求是启动内重复。SXXS 顺序减少一阶时间趋势影响，仍不能排除卡对、温度、编译缓存和内存放置的影响；结果描述本机这四次部署，不能单独解释为 NUMA 因果效应。启动编译与预热时间单列，不计入正式请求。

驱动在失败时保留记录，只停止通过 PID 身份核验的自有服务，并核对端口及四卡释放。通信有 240 秒超时和额外 10 秒终止上限，结束后有界检查进程表。每次复现须使用新目录，不能续写旧结果。

[2026-11-29 实测与原件](../../results/reports/tp2-topology.md)已完成。首臂首次构建编译缓存，后三臂复用缓存，自动 KV 预算也不同；报告同时列出启动配置与实际运行值。当前入口没有固定 KV 字节预算，也没有执行主动 NUMA 绑定，因此不能用作已控制这些变量的因果消融。
