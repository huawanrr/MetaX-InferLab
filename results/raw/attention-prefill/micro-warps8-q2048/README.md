# 窄 M32 全局注意力使用 8 个 warps 的单卡对照

在 C500 上从已验证的 `blockm32_q2048` 控制出发，`warps8_q2048` 只在原有窄守卫命中时显式传入 8 个 warps。两端编译元数据确认 4 → 8，设备 trace 记录每块 256 → 512 个线程，动态共享内存同为 65,536 字节。两端网格、M32、Q4、KV tile 16、单流水级和其余 launch 参数相同。CPU 对照执行真实包装函数，38 个输入中 7 个命中，31 个回退。包装函数以外的整个模块 AST 相同。[源码版本与 12 份冻结文件](source-commit.json) · [编译参数与缓存映射](cache-index.json)

## 计时与数值检查

固定 Q=2,048、8 个 query head、1 个 KV head、head dimension 512。每组先预热 3 次，再交错测 8 轮，每轮每臂 3 次；AB/BA 顺序各 4 轮。事件耗时取每臂 8 轮中位数，加速比为两臂中位数之比。Kineto 另采每臂一次设备 kernel。

| KV token | 4 / 8 warps 事件 ms | 加速比 | 耗时降幅 | 4 / 8 warps 设备 ms | BF16 不同位模式 |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 31.498 / 27.590 | 1.142× | 12.41% | 31.271 / 27.686 | 0 / 8,388,608 |
| 8,192 | 198.781 / 172.203 | 1.154× | 13.37% | 198.748 / 172.174 | 0 / 8,388,608 |
| 32,768 | 870.756 / 753.497 | 1.156× | 13.47% | 872.144 / 753.180 | 0 / 8,388,608 |

冒烟测试 8/8、长形状 3/3 通过，2K 目标在两个套件中分别运行。两臂输出全部有限且通过 FP32 对照门槛。GPU 在每个用例逐项比较 BF16 的 16 位整数表示，全部位模式相同。7 个回退用例的逐次 launch、编译散列和 BF16 结果均保持一致。归档提供运行时差异计数、冻结比较代码和独立设备 trace，未保存每个完整 GPU 输出张量。本次结果覆盖这些输入与单卡 kernel，整模型请求延迟及长文概率需另用服务对照测量。[冒烟原件](smoke.json) · [长形状原件](long.json) · [独立核验与逐轮加速比](verification.json)

## 运行与复算

源码提交 `228c269a61d5ca79139071e42bf158c6e5d426fd`。原始驱动于 09:40:56 UTC 正常退出，选定 GPU0 的进程数为零；09:41:12 UTC 的全机查询显示四卡无进程。[GPU0 回收](after.txt) · [全机复核](all-gpus-after.txt)

```bash
cd /data/MetaX-InferLab/repo
base=$(mktemp -d /data/MetaX-InferLab/runs/attention-warps8-XXXXXX)
CUDA_VISIBLE_DEVICES=0 bash kernels/attention_prefill/run_benchmark.sh "$base/run" 32 warps8_q2048 smoke-long
```

[完整原件包](attempt.tar.gz) 含 106 个运行现场文件及事后收集的编译产物、版本记录和哈希映射。原件包 SHA-256 为 `6054451c8cea5259216775e580c26f82a7171438feba95f227099279dc43e0ef`。从 9 个实际命中的编译散列各收集元数据、TTGIR、LLVM IR 和 mcfatbin，共 36 个文件。归档中保留了每条 Kineto 记录的 pid、tid 和 correlation。[完整编译缓存](compiled-cache.tar.gz)

在仓库根目录可用 Python 标准库核对源文件、编译散列、位差计数、逐轮耗时和原始 Kineto 设备事件。

```bash
p=results/raw/attention-prefill/micro-warps8-q2048
tmp=$(mktemp -d)
python3 "$p/verify.py" "$p/attempt.tar.gz" --output "$tmp/verification.json"
cmp "$p/verification.json" "$tmp/verification.json"
```
