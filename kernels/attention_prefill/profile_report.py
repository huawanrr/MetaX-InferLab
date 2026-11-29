"""Join per-call host annotations to actual device kernels by launch correlation."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/trace_analyzer"))
from moe import events, union_us


def analyze(path, calls):
    markers, launches, kernels = defaultdict(list), [], []
    for e in events(path):
        if e.get("ph") != "X" or "dur" not in e:
            continue
        cat, label = e.get("cat", ""), e.get("name", "")
        start, end = e["ts"], e["ts"] + e["dur"]
        corr = e.get("args", {}).get("correlation")
        thread = (e.get("pid"), e.get("tid"))
        if label in calls and cat in ("user_annotation", "cpu_op"):
            markers[thread].append((start, end, label))
        elif cat.endswith(("_runtime", "_driver")) and "launch" in label.lower() and corr is not None and corr > 0:
            launches.append((thread, start, end, corr))
        elif cat == "kernel":
            kernels.append((start, end, label, corr))
    timelines = {key: sorted(val) for key, val in markers.items()}
    starts = {key: [r[0] for r in rows] for key, rows in timelines.items()}
    parents = defaultdict(set)
    for key, start, end, corr in launches:
        index = bisect_right(starts.get(key, []), start) - 1
        if index >= 0:
            _, parent_end, tag = timelines[key][index]
            if end <= parent_end:
                parents[corr].add(tag)
    visible = {tag for rows in timelines.values() for _, _, tag in rows}
    linked = defaultdict(list)
    all_intervals = []
    symbols = defaultdict(list)
    for start, end, name, corr in kernels:
        all_intervals.append((start, end))
        symbols[name].append((start, end))
        if len(parents[corr]) == 1:
            tag = next(iter(parents[corr]))
            linked[tag].append({"name": name, "start_us": start, "duration_us": end - start})
    rows = []
    totals = defaultdict(list)
    for tag in sorted(visible):
        call = calls[tag]
        q, kv = call["views"]["q"], call["views"]["k"]
        group = f"h{q['shape'][-1]}_q{call['args']['max_seqlen_q']}_k{call['args']['max_seqlen_k']}"
        intervals = [(e["start_us"], e["start_us"] + e["duration_us"]) for e in linked[tag]]
        totals[group].extend(intervals)
        rows.append({"marker": tag, "layer": call["layer"], "kernel_page": kv["shape"][1], "kernels": linked[tag]})
    ranks = {calls[tag]["rank"] for tag in visible}
    if len(ranks) != 1:
        raise ValueError(f"Expected one observed rank per trace, found {sorted(ranks)} in {path.name}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    attention_intervals = [(event["start_us"], event["start_us"] + event["duration_us"])
                           for group in linked.values() for event in group]
    symbol_times = [{"name": name, "calls": len(times), "device_union_us": union_us(times)}
                    for name, times in symbols.items()]
    symbol_times.sort(key=lambda row: row["device_union_us"], reverse=True)
    return {"rank": ranks.pop(), "trace": path.name, "trace_sha256": digest,
            "all_kernel_active_union_us": union_us(all_intervals),
            "linked_attention_active_union_us": union_us(attention_intervals),
            "kernel_timeline_span_us": (max(end for _, end in all_intervals)
                                        - min(start for start, _ in all_intervals)) if all_intervals else 0,
            "kernel_symbols": symbol_times, "marked_calls": len(visible),
            "calls_with_linked_device_kernel": sum(bool(linked[t]) for t in visible),
            "group_device_union_us": {k: union_us(v) for k, v in sorted(totals.items())}, "calls": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=4)
    args = parser.parse_args()
    calls = {}
    installed = {}
    for path in args.worker.glob("rank-*-installed.json"):
        row = json.loads(path.read_bytes())
        installed[row["rank"]] = row
    for path in args.worker.glob("rank-*-calls.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["marker"] in calls:
                raise ValueError(f"Repeated call marker {row['marker']}")
            calls[row["marker"]] = row
    traces = sorted(args.trace.rglob("*.json.gz")) or sorted(args.trace.rglob("*.json"))
    results, errors = [], []
    for path in traces:
        try:
            results.append(analyze(path, calls))
        except (ValueError, OSError) as err:
            errors.append({"trace": path.name, "error": f"{type(err).__name__}: {err}"})
    coverage = Counter(row["rank"] for row in results if row["calls_with_linked_device_kernel"] == row["marked_calls"])
    for r in results:
        prefill_layers = {event["layer"] for event in r["calls"]
                          if calls[event["marker"]]["args"]["max_seqlen_q"] > 1}
        widths = {calls[event["marker"]]["views"]["q"]["shape"][-1] for event in r["calls"]
                  if calls[event["marker"]]["args"]["max_seqlen_q"] > 1}
        actual = installed.get(r["rank"], {}).get("attention_layers", [])
        if len(actual) != 60 or set(actual) != prefill_layers or widths != {256, 512}:
            errors.append({"rank": r["rank"], "installed_layers": len(actual),
                           "observed_prefill_layers": len(prefill_layers), "head_dims": sorted(widths),
                           "error": "Missing part of the 31B TP4 prefill path"})
    data = {"installed": installed, "observed_per_rank": dict(Counter(c["rank"] for c in calls.values())),
            "all_markers_linked_ranks": sorted(coverage), "errors": errors, "traces": results}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
    expected = set(range(args.ranks))
    if (set(coverage) != expected or set(installed) != expected or errors
            or any(r["calls_with_linked_device_kernel"] != r["marked_calls"] for r in results)):
        raise ValueError("Incomplete installation or device correlation coverage; inspect the saved counts")


if __name__ == "__main__":
    main()
