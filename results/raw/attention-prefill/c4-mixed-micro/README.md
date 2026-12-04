# 四并发混合批次的滑窗 Attention 微测

以服务已用的 `window_stage1_q2048` 完整模块为基线，追加三种 H256 原生 BF16 批次。每种批次的查询总长为 2,048，包含一个 2,047／2,046／2,045-token Prefill 分块和一到三个单 token 查询。候选让这些调用从 3 stages 改为 1 stage，两边均用 4 warps。真实服务中这三种批次各自的首次查询长度、布局和编译键可从四卡诊断复算。[四卡分派诊断](../c4-stage1-probe/README.md) · [参数守卫](../../../../kernels/attention_prefill/mixed_prepare.py)

121 项 CPU 分派检查覆盖 10 项候选命中及 111 项回退，其中包含 77 项原分派用例。单卡测了 9 种目标批次和 11 种回退，覆盖所有 Prefill 位置排列、滑窗边界、已有单请求优化、三个实际尾块、纯 Decode 3D 和 H512 全局层。20 个设备用例均通过 CPU FP32 参考的容差，合计 83,945,472 个 BF16 位置的输出逐位一致。11 种回退的执行配置和编译键在两臂相同。[单卡输入与设备用例](../../../../kernels/attention_prefill/mixed_benchmark.py) · [逐例复算](../../../processed/c4-mixed-micro.json)

每例预热后做三轮 ABBA／BAAB 交错测量，每个计时段连续调用三次。轮内先取同臂两段的中位数，再取三轮中位数。五个含历史上下文的目标中，GPU event 耗时约从 25 ms 降到 14.6 ms。全部 9 个目标的降幅为 **40.61%–42.29%**。两个编译键分别为 `4b50cb70…` 与 `4df4c60e…`，线程块动态共享内存分别为 58,368 B 与 25,600 B。单独采集的 40 份设备轨迹含 42 次 kernel，纯 Decode 回退的每臂各包含一次 Attention 和一次 reduce。轨迹样本独立于三轮正式计时。

首次运行将微测的 `softcap` 写成浮点 `0.0`。真实服务传入整数 `0`，导致首个目标用例的控制编译键与四卡诊断不符，脚本在数值校验和正式计时之前退出。按两份 TTIR 的函数签名定位参数类型后，只修正测试输入，并在新目录重测全部 20 例。两次运行结束都已释放设备，候选模块散列相同。[编译特化对照](softcap-specialization.txt) · [测试输入修正](https://github.com/huawanrr/MetaX-InferLab/commit/13febfcc1b3263df49e844cde3239620d2447e3d)

| 完整原件 | 大小 | SHA-256 |
| --- | ---: | --- |
| [首个编译键不符的尝试](c4-mixed-micro-7muOA5.tar.gz) | 395,844 B | `562b39b2349c8a8f25d95d8463d00210ee995ebc9cc8969c9a451e215355dbde` |
| [修正后的完整测试](c4-mixed-micro-fixed-DYwexY.tar.gz) | 1,356,924 B | `f393da932954bfb59b82c33abade6f4fdb7e548593f9ad4e22676d8752ea6444` |

复算程序从压缩包读取冻结源码、编译文件、计时步骤和设备轨迹，并核对现场保存的数值检查及退出状态。数值记录保存了校验统计，未保存完整张量。要独立重算每个 BF16 值，可在有 C500 的环境运行微测入口。[复算器](replay.py) · [实机运行入口](../../../../kernels/attention_prefill/run_mixed_benchmark.sh)

```bash
python3 results/raw/attention-prefill/c4-mixed-micro/replay.py --output /tmp/c4-mixed-micro.json
cmp results/processed/c4-mixed-micro.json /tmp/c4-mixed-micro.json
```
