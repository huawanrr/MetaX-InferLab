# Mooncake 2P2D 四并发原件

公开包内以 `baseline` 和 `stage1` 区分两次部署。每组有一波热身、三波正式请求、算术检查、四篇固定自然文本续写及一波同形调用观测。`sha256.json` 记录所有发布文件及相应采集文件的散列。自然文本记录公开样本索引、输入输出散列和长度。服务器和本地私有原件保留完整 token 序列。[结果与统计口径](../../../reports/pd-window-stage1-c4.md)

用 Python 3.12 或更新版本复算公开包。

```bash
python3 distributed/pd/window_stage1_c4_replay.py \
  results/raw/pd/window-stage1-c4/evidence.tar.gz /tmp/pd-window-stage1-c4.json
```
