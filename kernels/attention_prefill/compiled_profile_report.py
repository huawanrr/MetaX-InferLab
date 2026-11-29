"""Verify a compiled 31B TP4 8K:2 request and attribute individual prefill kernels to their launches."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/trace_analyzer"))
from moe import events, union_us


SOURCE = "d3e60b5b8fdf9002e5ed6f9cdf08950b5253c5a0ae5083f7174af5a8a2e2063b"
LENGTHS = (2048, 4096, 6144, 8192)
HEADS = {256: {"layers": 50, "warps": 4, "stages": 3, "page": 16, "kv_heads": 4, "m": 16, "q": 8, "tile": 32},
         512: {"layers": 10, "warps": 8, "stages": 1, "page": 32, "kv_heads": 1, "m": 32, "q": 4, "tile": 16}}
DIRECT = re.compile(r"(?:mc|cu|cuda|hip)(?:Module)?Launch(?:Cooperative)?Kernel(?:Ex)?(?:C)?(?:_v\d+)?(?:_ptsz)?$", re.I)


def require(test, message):
    if not test:
        raise ValueError(message)


def receipts(directory, rank):
    path = directory / f"rank-{rank}.jsonl"
    raw = path.read_bytes()
    begin, *rows, end = [json.loads(line) for line in raw.splitlines()]
    require(begin["kind"] == "begin" and end["kind"] == "end", "Incomplete RPC observation")
    require(begin["tag"] == directory.name and len(set(begin["layers"])) == len(begin["layers"]) == 60, "Unexpected tag or layers")
    require(all((r["rank"], r["pid"], r["source_sha256"], r["tag"]) == (rank, begin["pid"], SOURCE, begin["tag"])
                for r in (begin, *rows, end)), "Worker identity or source mismatch")
    groups = defaultdict(list)
    calls = {}
    for i, r in enumerate(rows, 1):
        require(r["kind"] == "call" and r["call"] == i and r["marker"] not in calls and "error" not in r, "Invalid call record")
        require(r["marker"] == f"inferlab_compiled/{begin['tag']}/r{rank}/c{i}" and r["layer"] in begin["layers"], "Unknown call marker/layer")
        calls[r["marker"]] = r
        if r["max_q"] == 1:
            require(r["max_k"] == 8193, "Unexpected observed decode KV length")
            continue
        dim, k = r["head_dim"], r["max_k"]
        require(dim in HEADS and k in LENGTHS and r["max_q"] == 2048 and r["num_seqs"] == 1, "Unexpected prefill shape")
        cfg = HEADS[dim]
        require(r["views"]["q"]["shape"] == [2048, 8, dim]
                and r["views"]["k"]["shape"][1:] == [cfg["page"], cfg["kv_heads"], dim]
                and r["views"]["k"]["shape"] == r["views"]["v"]["shape"], "Wrong prefill tensor geometry")
        require(r["softmax_scale"] == 1.0 and r["window_size"] == ([-1, -1] if dim == 512 else [1023, 0]), "Unexpected mask or scale")
        terminal, = r["launches"]
        meta, kwargs = terminal["compiled"], terminal["kwargs"]
        require(re.fullmatch("[0-9a-f]{64}", terminal["compiled_hash"]), "Missing actual compiled hash")
        require((meta["num_warps"], meta["num_stages"], meta["num_ctas"]) == (cfg["warps"], cfg["stages"], 1)
                and meta["shared"] > 0, "Wrong actual compiler configuration")
        require([kwargs[x] for x in ("BLOCK_M", "BLOCK_Q", "TILE_SIZE", "BLOCK_SIZE", "HEAD_SIZE", "IS_3D")]
                == [cfg["m"], cfg["q"], cfg["tile"], cfg["page"], dim, False], "Wrong terminal geometry")
        require("PV_ACCUMULATE" not in kwargs, "Unexpected PV specialization")
        groups[k, dim].append(r["layer"])
    for k in LENGTHS:
        require(sorted(groups[k, 512] + groups[k, 256]) == sorted(begin["layers"]), f"Missing/repeated layer at K={k}")
        for dim, cfg in HEADS.items():
            require(len(groups[k, dim]) == cfg["layers"] and set(groups[k, dim]) == set(groups[2048, dim]),
                    f"Incorrect H{dim} layer set at K={k}")
    require(end["summary"]["errors"] == 0 and end["summary"]["calls"] == len(rows)
            and end["summary"]["launches"] == sum(len(r["launches"]) for r in rows), "RPC summary conflicts with raw calls")
    return begin, calls, hashlib.sha256(raw).hexdigest()


def analyze(path, rank, receipt):
    begin, calls, receipt_sha = receipt
    scopes = defaultdict(list)
    direct, graphs = defaultdict(list), []
    devices = []
    device_ids = set()
    for e in events(path):
        if e.get("ph") != "X" or "dur" not in e:
            continue
        cat, name = e.get("cat", ""), e["name"]
        a = e.get("args", {})
        key = e.get("pid"), e.get("tid")
        start, stop = e["ts"], e["ts"] + e["dur"]
        corr = a.get("correlation")
        if name.startswith("inferlab_compiled/") and cat in ("cpu_op", "user_annotation"):
            require(name in calls and key[0] == begin["pid"], "Trace marker and observed worker disagree")
            scopes[key].append((start, stop, name))
        elif cat.endswith(("_runtime", "_driver")) and "graphlaunch" in name.lower():
            graphs.append({"symbol": name, "correlation": corr, "pid": key[0], "tid": key[1], "start_us": start, "end_us": stop})
        elif cat.endswith(("_runtime", "_driver")) and DIRECT.fullmatch(name) and isinstance(corr, int) and corr > 0:
            direct[corr].append((key, start, stop, name))
        elif cat == "kernel":
            device_ids.add(a.get("device"))
            devices.append({"symbol": name, "correlation": corr, "start_us": start, "end_us": stop,
                            "grid": a.get("grid"), "block": a.get("block"), "shared": a.get("shared memory"),
                            "registers_per_thread": a.get("registers per thread"), "stream": a.get("stream")})
    require(device_ids == {rank} and devices, f"Expected device events from physical rank {rank}, found {device_ids}")
    scopes = {key: sorted(items) for key, items in scopes.items()}
    starts = {key: [item[0] for item in items] for key, items in scopes.items()}
    visible = Counter(label for items in scopes.values() for _, _, label in items)
    parents = defaultdict(set)
    for corr, hosts in direct.items():
        for thread, start, end, name in hosts:
            pos = bisect_right(starts.get(thread, []), start) - 1
            if pos >= 0:
                _, parent_end, label = scopes[thread][pos]
                if end <= parent_end:
                    parents[corr].add(label)
    graph_corr = {e["correlation"] for e in graphs if isinstance(e["correlation"], int) and e["correlation"] > 0}
    counts = Counter(e["correlation"] for e in devices)
    linked = defaultdict(list)
    categories, symbols = defaultdict(list), defaultdict(list)
    measured = []
    for d in devices:
        corr, name = d["correlation"], d["symbol"]
        scope = "other_or_unattributed_device_kernel"
        if corr in graph_corr:
            scope = "kernel_with_graph_launch_correlation"
        elif name == "kernel_unified_attention" and len(parents[corr]) == len(direct[corr]) == counts[corr] == 1:
            marker, = parents[corr]
            r = calls[marker]
            if r["max_q"] > 1:
                term, = r["launches"]
                require(d["grid"] == list(term["grid"]) + [1] and d["block"] == [term["compiled"]["num_warps"]*64, 1, 1]
                        and d["shared"] == term["compiled"]["shared"], "Device launch geometry differs from returned compiled kernel")
                scope = f"h{r['head_dim']}_prefill"
            else:
                scope = "directly_linked_decode_attention"
            linked[marker].append(d)
            (host_pid, host_tid), host_start, host_end, host_symbol = direct[corr][0]
            measured.append({"marker": marker, "layer": r["layer"], "head_dim": r["head_dim"],
                             "max_q": r["max_q"], "max_k": r["max_k"], "compiled": r["launches"],
                             "host_launch": {"symbol": host_symbol, "pid": host_pid, "tid": host_tid,
                                             "start_us": host_start, "end_us": host_end, "correlation": corr},
                             "device": d})
        interval = (d["start_us"], d["end_us"])
        categories[scope].append(interval)
        symbols[name].append(interval)
    missing = [m for m,r in calls.items() if r["max_q"] > 1 and (visible[m] != 1 or len(linked[m]) != 1)]
    all_union = union_us((d["start_us"], d["end_us"]) for d in devices)
    checks = {group: {"device_events": len(times), "device_union_us": union_us(times),
                      "fraction_of_all_device_kernel_union": union_us(times)/all_union}
              for group,times in categories.items()}
    per_chunk = {}
    for k in LENGTHS:
        for dim in HEADS:
            times = [(v["device"]["start_us"], v["device"]["end_us"]) for v in measured if (v["max_q"],v["max_k"],v["head_dim"]) == (2048,k,dim)]
            per_chunk[f"q2048_k{k}_h{dim}"] = {"launches": len(times), "device_union_us": union_us(times)}
    with path.open("rb") as stream:
        trace_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"rank": rank, "pid": begin["pid"], "trace": path.name, "trace_sha256": trace_sha,
            "source_sha256": begin["source_sha256"], "receipt_sha256": receipt_sha,
            "receipt_prefill_calls": sum(r["max_q"] > 1 for r in calls.values()),
            "receipt_decode_calls": sum(r["max_q"] == 1 for r in calls.values()), "missing_prefill_markers": missing,
            "graph_launch_host_events": graphs, "all_device_kernel_union_us": all_union,
            "device_timeline_span_us": max(d["end_us"] for d in devices) - min(d["start_us"] for d in devices),
            "categories": checks, "prefill_by_chunk": per_chunk, "directly_linked_calls": measured,
            "device_symbols": sorted(({"symbol": s,"calls": len(t),"device_union_us":union_us(t)} for s,t in symbols.items()),
                                     key=lambda v: -v["device_union_us"])}


def main(args):
    results, errors = [], []
    require(not args.output.exists(), "Output already exists")
    paths = sorted(args.trace.rglob("*.json.gz")) or sorted(args.trace.rglob("*.json"))
    for rank in range(4):
        try:
            path, = [p for p in paths if re.match(fr"^rank{rank}[._-]", p.name)]
            result = analyze(path, rank, receipts(args.worker, rank))
            results.append(result)
            if result["missing_prefill_markers"]:
                errors.append({"rank": rank, "error": "Incomplete direct prefill correlation"})
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            errors.append({"rank": rank, "error": f"{type(exc).__name__}: {exc}"})
    if len(paths) != 4:
        errors.append({"error": f"Expected four trace files, found {len(paths)}"})
    report = {"ok": len(results) == 4 and not errors, "errors": errors, "ranks": results,
              "scope": "Per rank, union of all device kernel intervals. Category unions may overlap across streams. Graph kernels require a shared graph-launch correlation; remaining events stay unattributed."}
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    if not report["ok"]:
        raise ValueError(f"Incomplete compiled profile; inspect {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True, help="profile-calls/<tag> directory")
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
