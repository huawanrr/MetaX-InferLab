# Mooncake 2P2D 的 H256 滑窗实验原件

`evidence.tar.gz` 内含独立诊断、两次完整服务对照与单卡微测。包内 `sha256.json` 记录发布文件与采集文件的散列。两次正式服务各保存请求回执、提示来源和错误计数、双 rank 发送记录、后置 Attention 调用轨迹、启动和回收记录。单卡目录保留交错计时及两份目标编译元数据与 TTGIR。[结果与指标口径](../../../reports/pd-window-stage1.md)

`baseline-incomplete` 保存第一次基线运行的驱动报错和三条已完成的测量。完整对照使用 `baseline` 与 `stage1`。自然样本目录仅公开样本索引、输入输出散列及请求统计，实验机原件保留完整 token 序列。

复算入口可直接打开公开包，并检查包内文件散列。

```bash
python3 distributed/pd/window_stage1_replay.py \
  results/raw/pd/window-stage1/evidence.tar.gz /tmp/pd-window-stage1-replay.json
```
