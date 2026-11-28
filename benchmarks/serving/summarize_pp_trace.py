"""Summarize per-worker Kineto GPU kernel spans and named P2P operations.

The raw Chrome traces stay in the run's trace directory. Summed kernel time
can double-count concurrent streams. Active time merges overlapping intervals.
"""

import argparse
import collections
import gzip
import hashlib
import json
import re
from pathlib import Path


def merged_duration(intervals):
    total = 0.
    end = float("-inf")
    for left, right in sorted(intervals):
        total += max(0., right - max(left, end))
        end = max(end, right)
    return total


def summarize(path, timeline):
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open("r")) as handle:
        trace = json.load(handle)
    categories = collections.Counter()
    p2p = collections.defaultdict(list)
    kernel_names = collections.defaultdict(list)
    kernel_spans, transfer_spans = [], []
    rank_info = {m[0].lower(): int(m[1]) for m in re.findall(r"(PP|TP|DP|EP|rank)[_ ]?(\d+)", path.name, re.I)}
    pid = rank_info.get("rank", trace.get("distributedInfo", {}).get("rank", 0))
    for event in trace["traceEvents"]:
        if event.get("ph") != "X" or "dur" not in event:
            continue
        category, name = event.get("cat", ""), event["name"]
        duration = event["dur"]
        categories[category] += 1
        is_kernel = category.lower() in ("kernel", "gpu_kernel")
        if is_kernel:
            kernel_spans.append((event["ts"], event["ts"] + duration))
            kernel_names[name].append(duration)
        is_p2p = re.search(r"send|recv|receive", name, re.I) and re.search(r"mccl|nccl|c10d|gloo", name, re.I)
        if is_p2p:
            p2p[(category, name)].append(duration)
            if is_kernel:
                transfer_spans.append((event["ts"], event["ts"] + duration))
        if timeline is not None and (is_kernel or is_p2p):
            timeline.append({"name": name, "cat": category, "ph": "X", "pid": pid,
                             "tid": f"stream-{event.get('args', {}).get('stream', event.get('tid'))}"
                                    if is_kernel else "host-P2P",
                             "ts": event["ts"], "dur": duration})
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    # Worker trace filenames produced by vLLM may include the machine name.
    # Preserve only parallel coordinates and the digest in shareable results.
    return {
        "coordinates_in_filename": rank_info,
        "distributed_rank": trace.get("distributedInfo", {}).get("rank"),
        "base_time_ns": trace.get("baseTimeNanoseconds"),
        "sha256": digest, "complete_events_by_category": dict(categories),
        "kernel_count": len(kernel_spans),
        "summed_device_kernel_us": sum(right - left for left, right in kernel_spans),
        "merged_device_kernel_active_us": merged_duration(kernel_spans),
        "merged_named_p2p_kernel_us": merged_duration(transfer_spans),
        "named_p2p_events": [{"category": cat, "name": name, "durations_us": durations}
                             for (cat, name), durations in sorted(p2p.items())],
        "largest_kernels_by_total_duration": [
            {"name": name, "count": len(durations), "total_us": sum(durations)}
            for name, durations in sorted(kernel_names.items(), key=lambda item: -sum(item[1]))[:10]
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--timeline", type=Path, help="Optional shareable kernel/P2P Chrome trace, .json.gz")
    args = parser.parse_args()
    traces = sorted(args.trace_directory.rglob("*.pt.trace.json*"))
    if not traces:
        parser.error("No traces found")
    timeline = [] if args.timeline else None
    records = [summarize(path, timeline) for path in traces]
    if args.timeline and len({record["base_time_ns"] for record in records}) != 1:
        parser.error("Workers have distinct clock origins; cannot merge timelines")
    with args.output.open("x", encoding="utf-8") as output:
        json.dump({"workers": records}, output, indent=2)
        output.write("\n")
    if args.timeline:
        start = min((event["ts"] for event in timeline), default=0)
        for event in timeline:
            event["ts"] -= start
        with gzip.open(args.timeline, "xt", encoding="utf-8") as output:
            json.dump({"traceEvents": timeline}, output, separators=(",", ":"))
