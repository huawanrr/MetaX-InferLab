"""Summarize the completed four-card transport matrix from raw samples."""

import itertools
import json
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "results/raw/communication"


def read(name):
    return json.loads((RAW / name).read_text(encoding="utf-8"))


def collectives():
    measurements = {}
    for layout in ("bfloat16", "float16", "float32", "int32", "interleaved"):
        run = read(f"collective-{layout}.json")
        assert run["completed"] and len(run["cases"]) == 15
        for case in run["cases"]:
            assert case["correct_on_all_participating_ranks"] and len(case["rounds"]) == 3
            key = layout, case["input_bytes_per_rank"], case["op"]
            measurements[key] = case["p50_us"]
    return measurements


def main():
    peer = read("peer-copy.json")["cases"]
    pairs = set(itertools.permutations(range(4), 2))
    assert len(peer) == 36 and all(c["peer_access"] for c in peer)
    rows = [
        "# 四卡上的消息大小、rank 顺序和专家倾斜",
        "",
        "集合通信使用 PyTorch-MACA 的 MCCL 后端。每个测量点有三轮，每轮两次预热、五次计时，每次取所有参与 rank 中同步完成最慢的主机时间。AllGather 的每卡输出是输入的四倍，All-to-All 的输入均分给四张卡。表中的字节数均按每卡输入计算。",
        "",
        "| 每卡输入 | 数据类型 | AllReduce µs | AllGather µs | All-to-All µs |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    values = collectives()
    for size, label in ((4 * 1024, "4 KiB"), (1024**2, "1 MiB"), (64 * 1024**2, "64 MiB")):
        for dtype in ("bfloat16", "float16", "float32", "int32"):
            data = [values[dtype, size, op] for op in ("all_reduce", "all_gather", "all_to_all_single")]
            rows.append(f"| {label} | {dtype} | " + " | ".join(f"{v:,.1f}" for v in data) + " |")
    rows += ["", "BF16 的 64 MiB All-to-All 在默认 0,1,2,3 顺序和交错 0,2,1,3 顺序下，"
             f"中位耗时分别为 {values['bfloat16', 64*1024**2, 'all_to_all_single']:,.1f} 与 "
             f"{values['interleaved', 64*1024**2, 'all_to_all_single']:,.1f} µs。"
             "两个运行按顺序执行，改变的是进程看到的设备编号；物理互连保持相同。[全部尺寸和原始时间](../raw/communication/)",
             "", "## 定向设备拷贝", "",
             "对全部 12 个有向卡对，向预分配张量拷贝固定字节并同步两端，逐元素核对目标值。每个点三次预热、15 次正式计时。下表先计算每个卡对的中位有效带宽，再对同组卡对取中位数，单位为十进制 GB/s。",
             "", "| 拷贝大小 | 同 NUMA，4 个方向 | 跨 NUMA，8 个方向 |",
             "| --- | ---: | ---: |"]
    for size, label in ((65536, "64 KiB"), (4*1024**2, "4 MiB"), (64*1024**2, "64 MiB")):
        cases = [v for v in peer if v["bytes"] == size]
        assert {(v["source"], v["destination"]) for v in cases} == pairs
        speeds = [[v["effective_one_way_GB_s"] for v in cases
                   if (v["source"] // 2 == v["destination"] // 2) == same] for same in (True, False)]
        rows.append(f"| {label} | {statistics.median(speeds[0]):.2f} | {statistics.median(speeds[1]):.2f} |")
    rows += ["", "计时包含 Python 调用和设备同步。peer-access 可用性与实际复制耗时分别保留；传输经过的每一级硬件需另用链路计数确认。[逐卡对原始样本](../raw/communication/peer-copy.json)",
             "", "## DeepEP 面对极端热点", "",
             "按 Gemma 26B 的 hidden 2816、128 个专家、top-8 做 BF16 路由，检查激活来源、专家行数和回收结果。固定 8192 个输入 token/卡，报告各设备耗时最大值的中位数。均衡和偏向卡 0 的模式每 token 去两张卡，单卡集中的模式每 token 的八个专家都在卡 0。",
             "", "| 参与卡数 | 路由 | 每卡接收行数 | Dispatch ms | Combine ms |",
             "| ---: | --- | --- | ---: | ---: |"]
    for count in (2, 4):
        data = read(f"deepep-{count}gpu.json")
        assert data["completed"] and len(data["cases"]) == 12
        for case in data["cases"]:
            assert case["validated_on_all_ranks"]
            if case["input_tokens_per_rank"] != 8192:
                continue
            durations = case["stages"]
            received = " / ".join(map(str, case["dispatched_rows_per_destination"]))
            rows.append(f"| {count} | {case['pattern']} | {received} | "
                        f"{durations['dispatch']['p50_us']/1000:.3f} | {durations['combine']['p50_us']/1000:.3f} |")
    rows += ["", "两卡时，每个 token 去两个目的地意味着均衡和偏向卡 0 两种模式的目标 rank 集合相同。切为单卡热点也会减少总搬运行数。上述差值同时受接收倾斜和搬运量影响。该探针用预定路由测 dispatch/combine，真实模型中的专家矩阵乘和通知等待另见设备追踪。[两卡全部负载](../raw/communication/deepep-2gpu.json) · [四卡全部负载](../raw/communication/deepep-4gpu.json) · [模型内 trace](../../docs/07_moe_trace.md)",
             "", "[原始实验入口](../../benchmarks/communication/run_matrix.sh)"]
    (ROOT / "results/reports/communication.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
