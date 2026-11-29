# C500 全局 Prefill 的 PV 累加路径

31B TP4 的每个全局层在每张卡上处理 8 个 query 头和 1 个 KV 头，head 宽度为 512。当前可运行的窄版在最长 query 恰为 2,048 时使用 `BLOCK_M=32`、KV tile 16、4 个 warps 和 1 个 stage。本次从此前实测的编译缓存读取证据，并在独立目录验证一项待测改动的 Python 分派。没有启动候选 GPU kernel。[窄版实卡对照](../micro-blockm32-q2048/verification.json) · [窄版与宽版的 CPU 分派对照](../micro-blockm32-q2048/independent-cpu/cpu-wrapper-dispatch.json)

## 实测算力差距

按单请求实际因果位置，令 `P = q × (kv − q) + q × (q+1)/2`。将每个点积的乘加计作两个浮点运算，QK 和 PV 总有用计算量为 `4 × 8 × 512 × P`。softmax、掩码、填充和页表操作都消耗时间。下表分母取宽版实验独立 Kineto 的单次设备 kernel 时间。三个缓存长度在同一臂的编译指纹完全相同。[设备时间原件](../micro-blockm32/long.json)

| q | kv | M16 有用 TFLOP/s | M32 有用 TFLOP/s |
|---:|---:|---:|---:|
| 2,048 | 2,048 | 0.989 | 1.090 |
| 2,048 | 8,192 | 1.029 | 1.215 |
| 2,048 | 32,768 | 1.035 | 1.226 |

同卡 BF16 8192³ 稠密 GEMM 达到 226.94 TFLOP/s。该 GEMM 的整数次重复与已融合的注意力工作量不同。每轮注意力只处理 16 个 KV 位置，逻辑读取 16×512 个 K 和同样多的 V，共 32 KiB。M32 完整 tile 中两次矩阵乘合计约 1 MiFLOP，据此为 32 FLOP/B；M16 约为 16 FLOP/B。这个比值忽略 Q、输出、跨块缓存复用、边缘行及私有存储，实际 HBM 流量和准确的瓶颈占比仍待计数。此前同卡大 GEMM 和拷贝给出的经验转折点为 184.3 FLOP/B。[同卡校准](../../kernels-20261128/roofline/calibration.json)

## 实际编译产物

按 `inspection_launches[0].compiled_hash` 反查远端 `/root/.triton/cache/*/kernel_unified_attention.json`。对匹配的 M16 和 M32 两个目录读取 TTGIR、LLVM IR、JSON 和原始 mcfatbin，并对每个文件做 SHA-256。mcfatbin 为 Clang offload bundle，按 bundle 目录选中 `maca-mxc-metax-macahca--xcore1000` ELF，然后从 `.note` 的 MessagePack 描述取 `macahca.kernels[0]`。镜像中未找到对应目标的独立 objdump，机器码保存在原件，以下指令计数来自编译器 LLVM IR。[原始编译产物](compiled-cache.tar.gz) · [文件清单与 SHA-256](cache-index.json) · [镜像源码摘录、位置与 ELF 字段](installed-metadata.json)

| 观察项 | M16 | M32 |
|---|---:|---:|
| 每程序 query 位置 | 2 | 4 |
| warp 宽度 × warp 数 | 64 × 4 | 64 × 4 |
| 编译及实测 launch 的 shared bytes | 49,152 | 65,536 |
| ELF 的 `.mtreg_count` / `.streg_count` | 256 / 60 | 256 / 60 |
| 每线程静态 local bytes | 1,024 | 1,164 |
| 实机 Triton `n_spills` 返回字段 | 256 | 291 |

厂商 Triton 的 `backends/metax/driver.c` 第 119–122 行读取 `MC_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES` 后除以 4。MACA 头文件说明该属性以每线程字节为单位，ELF 的 `.private_memory_size` 与两臂结果吻合。动态 spill 次数、真实 local 读写量与 stall 周期本轮均未采集。ELF 的 `.share_memory_size=0` 为二进制静态字段，运行时动态共享内存取编译元数据与实测 launch。8 warps 对应 512 线程，恰达这些 ELF 记录的最大块尺寸。增加线程可能分摊工作，也可能增加每块寄存器需求。现有记录没有 8-warps 的布局、资源或耗时。[厂商驱动原文](installed-metadata.json)

## 待测的单一改动

当前循环先在 FP32 重标定上一轮输出 `acc *= alpha`，再执行 `acc += tl.dot(P.to(V.dtype), V)`。M32 TTGIR 将 PV 降为零初值的 `tt.dot`，随后在 `[32,512]` 的 FP32 输出上用 `math.fma(old_acc, alpha, PV)` 更新状态。LLVM IR 中对应 PV 部分的 32 个静态 MMA 调用全部带 `zeroinitializer`。输出头部和尾部的代表调用可在摘录中核对，完整 IR 在压缩包内。[M32 TTGIR](m32.ttgir.excerpt.txt) · [M32 LLVM IR](m32.llir.excerpt.txt)

草案保留既有的 `acc *= alpha`，在窄版原条件命中时使用 `acc = tl.dot(P.to(V.dtype), V, acc=acc)`。已安装的 Triton 支持这个 FP32 累加参数。如果编译器能直接把重标定输出送给 MMA，可能减少同时存活的临时值。新增参数 `PV_ACCUMULATE` 为编译期常量，默认 False。量化分支、旧版的非目标运算、tile、网格、warp 和 stage 保持现有定义。[建议改动](proposal.patch)

CPU 验证执行实际 Python wrapper 并截获最终 launch。38 例中 7 例开关为真，其余 31 例回退，所有原有参数、指针对象、网格和 launch 次数与窄版一致。将 False 分支折叠并移除新增的默认参数后，整个 kernel 的 Python AST 与窄版相同。签名变更仍可能改变编译指纹。目标分支的浮点舍入也可能改变。当旧累加值为 `1+2^-23`、alpha 为 `1-2^-24`、P 为 1、V 为 −1 时，旧 FP32 FMA 得到约 `5.96e-8`，先舍入重标定结果再累加则为 0。[CPU 结果](proposal-cpu.json) · [独立复核](independent-cpu.json)

## 复查和上卡门槛

从仓库根目录可以还原并检查这份建议。以下命令只使用此前的源码包、系统 `patch` 和 CPU 上的 Python。

```bash
E=results/raw/attention-prefill/pv-acc-analysis
TMP=$(mktemp -d)
tar -xOf results/raw/attention-prefill/micro-blockm32-q2048/attempt.tar.gz \
  run/modules/blockm32_q2048/triton_unified_attention.py > "$TMP/control.py"
cp "$TMP/control.py" "$TMP/proposed.py"
patch --batch "$TMP/proposed.py" < "$E/proposal.patch"
python "$E/check_proposal.py" "$TMP/control.py" "$TMP/proposed.py"
```

若安排上卡，以现有窄版 M32 为唯一对照。先检查 `q=2048, kv=2048` 是否实际编译、PV 的 IR 初值与编译资源有无变化，再测缓存长度 8K、32K。对全部位置检查非有限值、最大绝对差、相对 L2、不同元素数，并包含有相消与多轮最大值更新的有界输入。补测滑窗与 3D decode 的回退输出。随后以同形无 profiler 四卡服务比较长输入的贪心 token 和答案对数概率，确保质量问题确实经过 Q2048 的路径。新候选能否缩短私有值的生命周期、降低设备耗时，要以这些结果判定。
