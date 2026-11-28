# 一批 token 进入专家层之后

26B-A4B 有 128 个路由专家。四张卡按专家连续编号分片，每卡持有 32 个。模型为每个 token 选择 8 个专家，随后将 hidden state 送往这些专家，计算后将返回值按路由权重合并。观察整条路径，需要分别看模型实际做出的选择、卡间传输的行数和端到端响应。

## 实际路由集中在哪里

TP4 + EP4 eager 服务返回了算术、编程、地理和翻译四条请求的逐 token、逐层专家编号。190 个前向位置 × 30 层 × 每层 8 次选择，共 **45,600 次选择**。四个分片依次收到 11,338、12,350、10,089、11,823 次。跨层合计时最忙的 rank 只比平均高 8.3%，但第 14 层单独统计为 288、226、214、792 次。该层 rank 3 占 52.1%，为均值的 2.08 倍。若多个被选专家位于同一张目的卡，专家选择数和跨卡激活行数会不同。[四个请求及参数](../results/raw/baselines/routing/probe/requests.json) · [逐层选择计数](../results/raw/baselines/routing/probe/routing_summary.json)

## 同样的数据量怎样改变通信耗时

单独调用镜像的 DeepEP，以 BF16、hidden 2816、128 个专家和 top-8 构造确定的目的 rank。每个 token 的 8 个专家分布在两个 rank。每个样本的布局、派发和回收分别在屏障后开始，记录最慢 rank 完成设备同步时的墙钟时间。每种情况有 3 轮，每轮预热 3 次，计时 10 次。[逐阶段原始样本](../results/raw/baselines/deepep/metrics.json)

| 每卡输入 | 路由 | 各卡收到的激活行数 | 分配布局 P50 µs | Dispatch P50 µs | Combine P50 µs |
| ---: | --- | --- | ---: | ---: | ---: |
| 8 | 均衡 | 16 / 16 / 16 / 16 | 117 | 405 | 274 |
| 8 | 偏向卡 0 | 32 / 11 / 11 / 10 | 104 | 370 | 280 |
| 128 | 均衡 | 256 / 256 / 256 / 256 | 135 | 1,870 | 1,724 |
| 128 | 偏向卡 0 | 512 / 171 / 171 / 170 | 149 | 1,676 | 3,176 |

两个 128-token 负载的分发量同为 1,024 行，每行 5,632 字节。把更多激活集中在一个目的 rank 后，combine P50 增至 1.84 倍，dispatch P50 反而略降。对某一层做优化时，一个可检验的假设是把实际接收行数最多的 rank 分散到多个专家分片，可以缩短该层的 combine 尾部。验证需要重新放置相同权重、回放相同 token 的路由并检查最终输出。四条探针仅提供负载不均的线索。

## 哪种服务路径实际调用 DeepEP

补充矩阵将每卡输入扩到 512、2048、8192 token，并增加所有专家选择集中在一张卡的情形。四卡每卡 8192 token 时，在总分发行数相同的均衡和偏向卡 0 两个配置中，combine 中位数分别为 95.58 与 194.98 ms。另测了四种数据类型、五个消息尺寸的 MCCL 与 12 个有向卡对的设备拷贝。[通信矩阵与逐样本数据](../results/reports/communication.md)

在 4 张卡上保持 TP4、DP1，只加入 EP4，专家参数分片已生效。该布局在本版本的 `use_all2all` 判定为假。切到 TP1、DP4、EP4 后，启动命令显式选择 `deepep_high_throughput`。四个 Attention 副本各占一卡，模型日志选择 `MacaDeepEPHTAll2AllManager`、`DeepEPHTPrepareAndFinalize`，专家计算使用 `TritonExperts`。两条语义请求及三轮固定负载完成。512 输入、128 输出、并发 4 时，三种部署分别为 215.16、210.11、45.14 输出 token/s。[TP4](../results/raw/baselines/26b-tp4/metrics.json) · [TP4 + EP4](../results/raw/baselines/26b-tp4-ep4/metrics.json) · [DP4 + EP4](../results/raw/baselines/26b-dp4-ep4/metrics.json)

更换部署同时改变 Attention 宽度、请求落点和缓存命中率。端到端吞吐差值不能直接归给一个通信调用。另两次独立采集在真实 EP2 和 TP2 × DP2 × EP4 请求中对齐了 router、dispatch、专家 GEMM 和 combine，给出了每张卡在 prefill、decode 及协同步骤中的耗时。采集区间与吞吐压测分别记录。[模型内设备追踪与逐步归因](07_moe_trace.md)

## 两个两卡 Attention 副本怎样共用四个专家分片

本轮将四卡排成 TP2 × DP2。每个请求先交给一个两卡 Attention 副本，在专家层，四个 rank 一起完成 EP4。实机日志选择了 `MacaDeepEPHTAll2AllManager` 与 `DeepEPHTPrepareAndFinalize`。算术与地理请求依次返回 42、Paris。[实际命令](../results/raw/parallel/26b-tp2-dp2-ep4/command.sh) · [后端日志](../results/raw/parallel/26b-tp2-dp2-ep4/stdout.excerpt.txt)

固定 BF16、eager、512 输入、128 输出、并发 4，每轮 12 个正式请求，三轮共完成 36 个。输出吞吐、首 token P50、TPOT P50 的三轮中位数分别是 **39.44 token/s、1744.48 ms、87.86 ms**。每轮两个引擎分别完成 7 个请求，合计包含 12 个正式请求与 2 个预热请求。上节的 TP1 + DP4 + EP4 采用另一种执行模式和副本布局，两行数字不宜单独换算 TP 或 Graph 的收益。四个 worker 的模型内 trace 来自正式计时结束后的两条短请求。[三轮工作负载](../results/raw/parallel/26b-tp2-dp2-ep4/bench/) · [副本计数](../results/raw/parallel/26b-tp2-dp2-ep4/replica-counters.json) · [设备追踪](07_moe_trace.md)
