# Gemma 4 31B 的滑窗 Attention

四并发的后续对照已完成。保留下文的单请求分支，再扩展三种实际出现的混合批次，8K 四并发整波耗时减少 9.74%，输出吞吐提升 10.79%。[四并发分派、服务与质量实测](mixed-window-attention.md)

31B 四卡服务采用全局层 8 warps 后，把完整 H256 滑窗分块从 3 个流水级改为 1 个，8K、32K 输入的首 token 延迟分别降低 **19.58%、9.34%**，整条请求耗时降低 **10.97%、7.94%**。固定问答与四篇自然文本的输出、参考位置分数全部复现。后续在已测的 **TP4、BF16、compiled、并发 1、每次 Prefill 最多 2,048 token** 的 8K/32K 负载，以这个 1-stage 版本为基线。[四卡服务独立复算](../processed/window-serving-stage1.json) · [此前的全局层优化](attention-prefill.md#第三轮四卡验证8-warps-作为下一轮对照)

## 四卡请求里的滑窗层

四张 C500 用 TP4 运行 BF16 权重。贪心续写 2 个 token 前，8,192 个输入 token 分成四个 2,048-token 块。每个 rank 的每块经过 50 个滑窗层和 10 个全局层，四卡共 960 次 Prefill Attention 调用都已关联到实际设备 kernel。该请求全部输入都在本地计算，前缀命中与外部 KV 均为零。下表取同一张卡上 kernel 执行区间的并集，分母含该卡所有设备 kernel。[逐 rank 计数、分母与采样回执](../processed/profile-compiled-warps8.json)

| 每 rank 的 Prefill | 每个分块的层数 | 四块累计设备时间 | 占本卡全部 kernel 活跃时间 |
| --- | ---: | ---: | ---: |
| H256，最近 1,024 个位置 | 50 | 4.614–4.822 秒 | 44.36%–46.37% |
| H512，全局 | 10 | 3.966–4.245 秒 | 38.13%–40.82% |

以 rank 0 为例，四个分块在滑窗层累计花了 0.955、1.232、1.233、1.233 秒。第一个分块从空上下文开始，后面三块都已有完整的 1,024-token 历史窗口。同期全局层的四个值是 0.275、0.756、1.239、1.721 秒。Decode 通过图回放提交，每张卡可关联到一次图启动和 1,204 个设备 kernel，逐层时间无法从这份记录拆出。正式请求时延另用关闭 profiler 的服务采集。[四份设备 trace 和复算命令](../raw/attention-prefill/profile-compiled-warps8/README.md)

## 单卡比较

控制组使用已采用的完整 `warps8_q2048` 模块，SHA-256 以 `d3e60b5b` 开头。目标调用是单条 BF16 文本序列、Q 恰为 2,048、头维度 256、8 个 Q 头与 4 个 KV 头、16-token 交错页、尺度 1 和因果 1,024-token 滑窗。控制端使用 4 warps、3 个流水级，每块共享内存 58,368 字节。五个目标形状均命中与服务相同的编译散列 `0f5c289a…`。[调用条件及固定源码](../../kernels/attention_prefill/window_prepare.py) · [服务实际编译文件](../raw/attention-prefill/profile-compiled-warps8/README.md)

每个形状共享同一组输入和打乱页号的 KV，预热后做三轮计时。每轮按 ABBA 或 BAAB 顺序，两臂各两次，每次连续执行三次；先取轮内两次的中位数，再取三轮中位数。下表单位为每次调用毫秒，按 GPU event 取数，可能包含重复 launch 的间隙。同步主机用时和单次独立 Kineto 轨迹存于原件。[微基准和数值判据](../../kernels/attention_prefill/window_benchmark.py)

| KV 长度 | 1-stage 试验的控制 → 候选（毫秒） | 1 stage 耗时变化 | 2 stages | 2 warps | 8 warps |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 19.387 → 11.489 | −40.74% | −14.98% | +0.95% | +18.25% |
| 4,096 | 25.003 → 14.543 | −41.84% | −14.96% | +1.98% | +18.22% |
| 6,144 | 24.992 → 14.540 | −41.82% | −14.85% | +1.81% | +18.52% |
| 8,192 | 24.977 → 14.548 | −41.75% | −14.88% | +1.97% | +18.44% |
| 32,768 | 24.971 → 14.544 | −41.76% | −14.77% | +1.84% | +18.22% |

四个候选在独立进程中各自与同一份控制代码交错计时。各列百分比都用该次运行自己的控制中位数计算。2、8 warps 两组均保留 3 个流水级，执行线程块分别为 128、512 个线程，两个配置的耗时均增加。只改流水级时，两组仍各用 256 个线程；2 stages 每块共享内存仍为 58,368 字节，1 stage 减为 25,600 字节。设备 trace 与编译元数据证实这些资源差别，具体的访存流量和指令等待时间尚无动态计数。[8-warps 原件](../raw/attention-prefill/window-tuning/window_warps8_q2048/) · [2-warps 原件](../raw/attention-prefill/window-tuning/window_warps2_q2048/) · [2-stage 原件](../raw/attention-prefill/window-tuning/window_stage2_q2048/) · [1-stage 原件](../raw/attention-prefill/window-tuning/window_stage1_q2048/)

每个候选都有 77 个 CPU 分派用例，再测五个目标形状和四个设备回退形状。四组的全部 36 个设备用例均通过 CPU FP32 分页参考，两臂 BF16 输出的位差异为零。四个回退覆盖窗口边缘的 33-token 输入、Q=2,047、混合序列和原有 H512 全局 8-warp 路径，各组回退的编译散列在两臂间保持一致。[分派检查](../../kernels/attention_prefill/check_window.py) · [汇总及逐例回放](../processed/window-tuning.json)

## 四卡服务验证

选定的 1-stage 候选只更改完整滑窗分块，控制端仍是已采用的全局 8-warps 版本。四卡服务固定每 rank 36 GiB KV，实际池为 58,982 个块。8K/32K 输入各生成 128 个 token，在并发 1 下各做一次热身、三次正式请求。每条请求使用新 cache salt，所有输入都在本地计算，每个配对的输入、输出 token ID 和解码文本均相同。运行顺序为先候选、后控制，每臂单独启动一次，性能数字包含可能的顺序效应。[服务运行入口](../../kernels/attention_prefill/run_window_serving.sh)

| 负载 | 首 token，控制 → 1 stage | 整条请求，控制 → 1 stage | 每后续 token，控制 → 1 stage |
| --- | ---: | ---: | ---: |
| 8K 输入、128 输出 | 10.445 → 8.400 秒（−19.58%） | 18.682 → 16.633 秒（−10.97%） | 64.782 → 64.646 毫秒 |
| 32K 输入、128 输出 | 92.518 → 83.875 秒（−9.34%） | 108.737 → 100.105 秒（−7.94%） | 127.706 → 127.833 毫秒 |

表中每个耗时都是各臂三次正式请求的中位数。百分比用两臂中位数之比计算，热身不参与。设备侧只改 Prefill，端到端收益也主要出现在首 token 之前。单卡滑窗调用约 41% 的降幅和整条请求 8%–11% 的降幅采用了不同的计时范围。[现场逐对时延和输出](../raw/attention-prefill/serving-window-stage1/performance-compare.json)

两臂先完成性能请求，再做固定八题，均答对七题，同错 `follow`。八份贪心输出 token 和 220 个参考位置分数逐项相同，平均 NLL 同为 0.065164。随后才在四个 worker 挂载观测器，从四篇 WikiText 文章各取一个居中的 4,096-token 窗口，在两个 2,048-token 分块的末尾各取 128 个位置计分。1,024 个参考位置的分数逐个相同，平均 NLL 同为 7.191674，四段 64-token 贪心续写也逐 token 一致。两臂均正常退出并释放四卡。[固定问答比较](../raw/attention-prefill/serving-window-stage1/quality-compare.json) · [长文逐位置复算](../raw/attention-prefill/serving-window-stage1/long-quality-scalar-comparison.json)

每臂的四篇长文合计观察到 1,600 个 H256 目标调用和 320 个 H512 全局调用。H256 实际编译参数由 4 warps、3 stages 改为 4 warps、1 stage，H512 在两臂均为 8 warps、1 stage。首次导出编译文件时，脚本按连续编号寻找 `doc-1`，遇到 `FileNotFoundError`。实际文章编号是 0、5、9、14，按实际编号可以定位观察记录。服务测量、质量验收与回收在此次导出前均已完成。当前证据覆盖单并发、固定 KV 池与这批输入，并发 4 和更广泛语料仍待验证。[完整实测及公开归档说明](../raw/attention-prefill/serving-window-stage1/README.md) · [编译文件与导出记录](../raw/attention-prefill/window-stage1-serving-codegen/README.md)

服务对照的长文输入与上轮相同。下面给出当前实验机的调用，脚本启动前会校验样本文件的 SHA-256。在新机器可按所链接的版本、分词器和文章范围重新生成该文件。[固定样本的重建命令](../raw/attention-prefill/serving-warps8-q2048/README.md)

```bash
scratch=$(mktemp -d /data/MetaX-InferLab/runs/window-serving-replay-XXXXXX)
samples=/data/MetaX-InferLab/runs/attention-warps8-serving-etbqae/run/long-quality-samples.json
bash kernels/attention_prefill/run_window_serving.sh "$scratch/run" window_stage1_q2048 "$samples" candidate-first
```

### 重跑单卡微基准

在已配置 MetaX 环境的仓库根目录执行，每次选择一个候选并创建独立目录。[运行入口](../../kernels/attention_prefill/run_window_benchmark.sh)

```bash
candidate=window_stage1_q2048
scratch=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 bash kernels/attention_prefill/run_window_benchmark.sh "$scratch/run" "$candidate"
```
