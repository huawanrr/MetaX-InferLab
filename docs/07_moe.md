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

在 4 张卡上保持 TP4、DP1，只加入 EP4，专家参数分片已生效。该布局在本版本的 `use_all2all` 判定为假。切到 TP1、DP4、EP4 后，启动命令显式选择 `deepep_high_throughput`。四个 Attention 副本各占一卡，模型日志选择 `MacaDeepEPHTAll2AllManager`、`DeepEPHTPrepareAndFinalize`，专家计算使用 `TritonExperts`。两条语义请求及三轮固定负载完成。512 输入、128 输出、并发 4 时，三种部署分别为 215.16、210.11、45.14 输出 token/s。[TP4](../results/raw/baselines/26b-tp4/metrics.json) · [TP4 + EP4](../results/raw/baselines/26b-tp4-ep4/metrics.json) · [DP4 + EP4](../results/raw/baselines/26b-dp4-ep4/metrics.json)

更换部署同时改变 Attention 宽度、请求落点和缓存命中率。端到端吞吐差值不能直接归给一个通信调用。服务内逐层 router / dispatch / expert GEMM / combine 的时长仍需与同批请求的设备追踪对齐。
