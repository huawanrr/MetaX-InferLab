# PV 微基准的 CPU 集成核验

`pvacc_q2048` 的 `baseline` 目录实际装载 `blockm32_q2048`（`5890064c…`），候选源码为 `591e23ce…`。省略候选名仍生成 `tile32`，原有三组候选和各自对照的源码指纹均通过核验。[五种生成方式与逐例分派](audit.json) · [完整 SHA256](sha256.json)

38 组输入经过实际 Python wrapper，其中 7 组启用 PV 累加，31 组保留原分派。两臂的 grid、输入对象和既有 launch 参数全部一致。再用同一组输入检查微基准的实际观测器，逐项比对它记录的调用次数、参数、张量角色、步幅和偏移。两臂各自的输出张量保持独立，K/V 共用的缩放张量同时列出两个角色。更换对照标签和改动已生成的候选源码均被校验器拒绝。[观测器逐例记录](integrated-observer.json) · [两次拒绝结果](tamper.json)

归档保留两次分派审查的原始 JSON。复算使用相同的冻结源码与[既有 38 组用例](../micro-blockm32-q2048/independent-cpu/compare_wrappers.py)，以形状和步幅对象模拟张量，在设备调用边界拦截执行。核验结果覆盖主机端选型和记录逻辑；编译资源、设备计算结果和耗时另由实卡测量。

在安装了同版 vLLM 源码的环境中，从仓库根目录运行以下命令。未安装 vLLM 时，可追加 `--stock` 并传入同一 SHA256 的原始 `triton_unified_attention.py`。如输出目录已存在，换用一个新的目录。

```bash
out=$(mktemp -d)
python3 results/raw/attention-prefill/pv-integration-cpu/reproduce.py --output "$out/results"
```

脚本会写出三份 JSON，并和归档逐字段核对。[复算入口](reproduce.py)
