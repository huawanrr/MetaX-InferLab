"""Pair four simultaneous fixed natural-text requests after formal performance work.

Each arm has one observer interval around the entire wave. Request order, chunk
boundaries and the number of scheduler steps may differ between the two arms.
Raw HTTP and all worker launch records are retained for an offline comparison.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import sys
import threading
import time
from uuid import uuid4

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import long_quality as q

CONTROL = "window_stage1_q2048"
CONTROL_SHA = "26efa2bd6370bf968b51d69b90a5353b4fedd4df426a2b1bcb75308a5221275d"
CANDIDATE = "mixed_window_stage1_q2048"
CANDIDATE_SHA = "809573cd4e2ecc059505f892609ea8fd886029513bc5f140705ba3426b4927af"
MODULE = "triton_unified_attention.py"
LANES = 4
EXPECTED = {"local_compute": LANES * q.LENGTH, "local_cache_hit": 0, "external_kv_transfer": 0}


def need(test, message):
    if not test:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def packed(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def manifest(path, check_files=False):
    data = read(path)
    modules = data.get("modules", {})
    need(data.get("baseline_variant") == CONTROL and data.get("candidate") == CANDIDATE
         and modules == {"baseline": CONTROL_SHA, CANDIDATE: CANDIDATE_SHA},
         "Expected the accepted stage1 control and frozen mixed candidate")
    if check_files:
        for arm, digest in modules.items():
            need(sha256((path.parent / arm / MODULE).read_bytes()).hexdigest() == digest,
                 "A prepared module differs from its manifest")
    return data


def workers(folder, arm, digest):
    rows = [read(p) for p in sorted(folder.glob("rank-*.json"))]
    need(len(rows) == 4 and [r["rank"] for r in rows] == list(range(4))
         and len({r["pid"] for r in rows}) == 4, "Expected four distinct startup workers")
    for r in rows:
        need(type(r["pid"]) is int and r["pid"] > 0 and r["source_sha256"] == digest
             and Path(r["source"]).parts[-3:] == ("modules", arm, MODULE)
             and len(set(r["layers"])) == len(r["layers"]) == 60
             and re.fullmatch(r"[0-9a-f]{64}", r["backend_sha256"])
             and r["runtime_environment"] == {"VLLM_SERVER_DEV_MODE": "1", "PYTHONFAULTHANDLER": "1"},
             "Wrong startup source, layer set or environment")
    need(len({(r["backend_sha256"], tuple(sorted(r["layers"]))) for r in rows}) == 1,
         "TP4 workers disagree on backend or layer identities")
    return rows


def receipts(folder, action, tag, startup):
    body, response = q.read_exchange(folder / action, "/collective_rpc")
    need(body == q.rpc_body(action, tag), "Observer request differs from the wave tag")
    rows = sorted(response["results"], key=lambda r: r["rank"])
    need(len(rows) == 4 and [r["rank"] for r in rows] == list(range(4)), "Missing four RPC receipts")
    for row, expected in zip(rows, startup, strict=True):
        need(all(row[k] == expected[k] for k in ("rank", "pid", "source_sha256")), "Worker identity changed")
        if action == "status":
            need(row["active"] is False, "Observer was attached before the quality wave")
        else:
            need((row["action"], row["tag"]) == (action, tag)
                 and PurePosixPath(row["path"]).parts[-3:] == ("quality-trace", tag, f"rank-{row['rank']}.jsonl"),
                 "Wrong observer action, tag or output path")
    return rows


def rpc(base, folder, action, tag, startup, timeout):
    dest = folder / action
    dest.mkdir()
    q.exchange(base, q.rpc_body(action, tag), dest, min(timeout, 35), "/collective_rpc")
    return receipts(folder, action, tag, startup)


def target(row):
    ns, total, max_q = row["num_seqs"], row["q"]["shape"][0], row["max_q"]
    return row["head_dim"] == 256 and total == 2048 and 2 <= ns <= 4 and max_q == 2049 - ns


def launch_geometry(row, arm):
    """Check native text Prefill views and the only intended stage change."""
    dim, ns, max_q = row["head_dim"], row["num_seqs"], row["max_q"]
    total = row["q"]["shape"][0]
    need(dim in (256, 512) and type(ns) is int and 1 <= ns <= 4 and max_q > 1
         and 1 < total <= 2048 and max_q <= total and len(row["launches"]) == 1,
         "Unexpected Prefill batch geometry")
    page, heads = (16, 4) if dim == 256 else (32, 1)
    for name in ("q", "out"):
        view = row[name]
        need(view["shape"] == [total, 8, dim] and view["stride"] == [8 * dim, dim, 1]
             and view["dtype"] == "torch.bfloat16", "Unexpected Q/output native views")
    for name in ("k", "v"):
        view = row[name]
        need(view["shape"] == [58982, page, heads, dim]
             and view["stride"] == ([32768, 2048, 512, 1] if dim == 256 else [32768, 1024, 1024, 1])
             and view["dtype"] == "torch.bfloat16", "Unexpected fixed-pool K/V view")
    need(row["v"]["offset"] - row["k"]["offset"] == dim, "K/V are not the native interleaved views")
    old_full = dim == 256 and ns == 1 and total == max_q == 2048
    changed = target(row)
    if dim == 256:
        bm, bq, tile, warps = 16, 8, 32, 4
        stages = 1 if old_full or (changed and arm == CANDIDATE) else 3
        explicit = {"num_stages": 1} if stages == 1 else {}
    else:
        bm, bq, tile, stages = (32, 4, 16, 1) if max_q == 2048 else (16, 2, 16, 1)
        warps = 8 if max_q == 2048 else 4
        explicit = {"num_stages": 1, **({"num_warps": 8} if warps == 8 else {})}
    launch = row["launches"][0]
    expected = {"BLOCK_M": bm, "BLOCK_Q": bq, "TILE_SIZE": tile, "BLOCK_SIZE": page,
                "HEAD_SIZE": dim, "IS_3D": False, **explicit}
    meta = launch["compiled"]
    need(launch["kwargs"] == expected and launch["grid"] == [total // bq + ns, heads]
         and (meta["num_warps"], meta["num_stages"], meta["num_ctas"]) == (warps, stages, 1)
         and type(meta["shared"]) is int and meta["shared"] > 0,
         "Actual launch differs from the arm's expected warp/stage/geometry")
    return "mixed_target" if changed else "existing_single" if old_full else "other_prefill"


def trace(raw, begin, end, arm):
    first, *calls, last = [json.loads(line) for line in raw.splitlines()]
    need(first["kind"] == "begin" and last["kind"] == "end" and begin["path"] == end["path"]
         and all(first[k] == v for k, v in begin.items()) and all(last[k] == v for k, v in end.items()),
         "Trace endpoints do not match RPC receipts")
    identity = ("rank", "pid", "tag", "source_sha256")
    need(all(all(row[k] == begin[k] == end[k] for k in identity) for row in [first, *calls, last]),
         "Worker identity changed inside the wave")
    layers = set(first["layers"])
    need(len(first["layers"]) == len(layers) == 60 and first.get("tensor_contents_read") is True,
         "Expected the concurrency observer and sixty layers")
    groups, samples, prefill, fallback = {}, {}, [], {}
    geometry_histogram = Counter()
    for index, row in enumerate(calls, 1):
        need(row["kind"] == "call" and row["call"] == index and "error" not in row
             and row["layer"] in layers and row["launches"], "Missing call, layer or terminal launch")
        for launch in row["launches"]:
            need(re.fullmatch(r"[0-9a-f]{64}", launch["compiled_hash"])
                 and "PV_ACCUMULATE" not in launch["kwargs"], "Invalid compiler identity or unexpected arithmetic option")
        key = (row["max_q"], row["max_k"], row["head_dim"])
        group = groups.setdefault(key, {"calls": 0, "launches": 0, "layers": set(), "hashes": set(), "warps": Counter()})
        group["calls"] += 1
        group["launches"] += len(row["launches"])
        group["layers"].add(row["layer"])
        for launch in row["launches"]:
            group["hashes"].add(launch["compiled_hash"])
            group["warps"][str(launch["compiled"]["num_warps"])] += 1
        sample_key = row["geometry_sample_key"]
        if row["query_lengths_sampled_now"]:
            need(sample_key not in samples and "first_geometry_sample" in row, "Duplicate geometry sample")
            sample = row["first_geometry_sample"]
            offsets = sample["cu_seqlens_q"]
            need(sample == {"cu_seqlens_q": offsets, "query_lengths": [b - a for a, b in zip(offsets, offsets[1:])],
                            "num_seqs": row["num_seqs"], "total_q": row["q"]["shape"][0], "max_q": row["max_q"]}
                 and len(offsets) == row["num_seqs"] + 1 and offsets[0] == 0
                 and all(type(x) is int for x in offsets) and all(a <= b for a, b in zip(offsets, offsets[1:]))
                 and offsets[-1] <= row["q"]["shape"][0] and max(sample["query_lengths"]) <= row["max_q"],
                 "Invalid first query-length sample")
            samples[sample_key] = sample
        need(sample_key in samples and sample_key == f"s{row['num_seqs']}-q{row['q']['shape'][0]}-m{row['max_q']}",
             "Missing or inconsistent geometry sample reference")
        if row["max_q"] > 1:
            category = launch_geometry(row, arm)
            prefill.append((row, category))
            if category == "mixed_target":
                observed = samples[sample_key]["query_lengths"]
                need(sorted(observed) == [1] * (row["num_seqs"] - 1) + [row["max_q"]],
                     "The first sample does not prove a full mixed Prefill/decode batch")
            geometry_histogram[(row["num_seqs"], row["q"]["shape"][0], row["max_q"], row["max_k"],
                                row["head_dim"], row["launches"][0]["compiled"]["num_stages"], category)] += 1
            if category != "mixed_target":
                signature = packed([row[k] for k in ("num_seqs", "max_q", "max_k", "head_dim", "q", "k", "v", "out")]
                                   + [[l["grid"], l["kwargs"]] for l in row["launches"]])
                value = packed([[l["compiled_hash"], l["compiled"]] for l in row["launches"]])
                fallback.setdefault(signature, set()).add(value)
    need(prefill and len(prefill) % 60 == 0, "Incomplete sixty-layer Prefill step")
    steps = []
    layer_partition = None
    for offset in range(0, len(prefill), 60):
        entries = prefill[offset:offset + 60]
        rows = [r for r, _ in entries]
        need({r["layer"] for r in rows} == layers and len({(r["num_seqs"], r["q"]["shape"][0], r["max_q"], r["max_k"]) for r in rows}) == 1,
             "A Prefill step is missing layers or mixes different batch geometry")
        partition = {dim: sorted(r["layer"] for r in rows if r["head_dim"] == dim) for dim in (256, 512)}
        need(len(partition[256]) == 50 and len(partition[512]) == 10
             and (layer_partition is None or partition == layer_partition), "Changed H256/H512 layer partition")
        layer_partition = partition
        steps.append({"num_seqs": rows[0]["num_seqs"], "total_q": rows[0]["q"]["shape"][0], "max_q": rows[0]["max_q"],
                      "max_k": rows[0]["max_k"],
                      "mixed_target": sum(c == "mixed_target" for _, c in entries) == 50})
    summary = end["summary"]
    need(summary["errors"] == 0 and summary["calls"] == len(calls)
         and summary["launches"] == sum(g["launches"] for g in groups.values())
         and len(summary["groups"]) == len(groups), "Observer summary differs from raw calls")
    seen = set()
    for report in summary["groups"]:
        key = tuple(report[k] for k in ("max_q", "max_k", "head_dim"))
        group = groups[key]
        need(key not in seen and report["calls"] == group["calls"] and report["launches"] == group["launches"]
             and report["errors"] == report["pv_true"] == 0 and report["pv_false"] == report["pv_absent"] == group["launches"]
             and report["layers"] == sorted(group["layers"]) and report["distinct_layers"] == len(group["layers"])
             and report["compiled_num_warps"] == dict(group["warps"]) and report["compiled_hashes"] == sorted(group["hashes"]),
             "RPC group differs from raw launch records")
        seen.add(key)
    need(any(s["mixed_target"] for s in steps), "No actual mixed target Prefill was observed")
    return {"rank": begin["rank"], "pid": begin["pid"], "raw_sha256": sha256(raw).hexdigest(),
            "source_sha256": begin["source_sha256"], "calls": len(calls), "prefill_calls": len(prefill),
            "observed_other_calls": len(calls) - len(prefill), "steps": steps, "layers": layer_partition,
            "first_geometry_samples": samples,
            "geometry": [{"num_seqs": k[0], "total_q": k[1], "max_q": k[2], "max_k": k[3], "head_dim": k[4],
                          "stages": k[5], "category": k[6], "calls": n} for k, n in sorted(geometry_histogram.items())],
            "fallback_specializations": {k: sorted(v) for k, v in sorted(fallback.items())}}


def read_arm(root, arm):
    need(not any((root / name).exists() for name in ("error.json", "end-error.json")), "The observed wave failed")
    config = read(root / "manifest.json")
    modules = manifest(root / "modules-manifest.json")
    samples = json.loads(gzip.decompress((root / "samples.json.gz").read_bytes()))
    q.validate_samples(samples)
    need(config["model"] == q.MODEL and config["arm"] == arm and config["source_sha256"] == modules["modules"][arm]
         and config["concurrency"] == 4 and re.fullmatch(r"c4q-[0-9a-f]{32}", config["tag"])
         and [e["sample"] for e in config["requests"]] == list(q.ARTICLES), "Wrong natural-wave manifest")
    startup = workers(root / "provenance", arm, modules["modules"][arm])
    receipts(root, "status", config["tag"], startup)
    starts, ends = [receipts(root, action, config["tag"], startup) for action in ("begin", "end")]
    begin_time, end_time = [read(root / action / "http-timing.json") for action in ("begin", "end")]
    status_time = read(root / "status/http-timing.json")
    rpc_ticks = [t[k] for t in (status_time, begin_time, end_time) for k in ("start_mono_ns", "end_mono_ns")]
    need(all(type(t) is int and t > 0 for t in rpc_ticks) and all(a < b for a, b in zip(rpc_ticks, rpc_ticks[1:])),
         "Observer RPC timestamps are not ordered")
    documents, intervals = [], []
    for doc, entry in zip(samples["documents"], config["requests"], strict=True):
        folder = root / f"doc-{doc['sample']}"
        need(not (folder / "error.json").exists(), "A natural request failed")
        request, response = q.read_exchange(folder)
        need(re.fullmatch(r"c4doc-[0-9a-f]{32}", entry["request_id"]) and re.fullmatch(r"[0-9a-f]{32}", entry["salt"])
             and request == q.payload(doc["input_ids"], entry["request_id"], entry["salt"]), "Natural request contract changed")
        timing = read(folder / "http-timing.json")
        interval = timing["start_mono_ns"], timing["end_mono_ns"]
        need(all(type(t) is int and t > 0 for t in interval)
             and begin_time["end_mono_ns"] < interval[0] < interval[1] < end_time["start_mono_ns"], "A request was outside the wave observer")
        intervals.append(interval)
        values = q.scores(request, response)
        text = response["choices"][0]["text"]
        need(isinstance(text, str), "Missing generated text")
        documents.append({"sample": doc["sample"], "request_id": entry["request_id"], "salt": entry["salt"], "text": text, **values})
    need(max(a for a, _ in intervals) < min(b for _, b in intervals), "The four HTTP requests did not overlap")
    counters = [q.counters(gzip.decompress((root / f"{phase}.prom.gz").read_bytes())) for phase in ("before", "after")]
    need({key: counters[1][key] - value for key, value in counters[0].items()} == EXPECTED, "Wrong whole-wave prompt sources")
    traces = [trace(gzip.decompress((root / f"rank-{first['rank']}.jsonl.gz").read_bytes()), first, last, arm)
              for first, last in zip(starts, ends, strict=True)]
    for row, source in zip(traces, startup, strict=True):
        need(set(row["layers"][256]) | set(row["layers"][512]) == set(source["layers"]),
             "Observed layers differ from startup provenance")
        row["backend_sha256"] = source["backend_sha256"]
    need(all(r["steps"] == traces[0]["steps"] and r["layers"] == traces[0]["layers"] for r in traces), "TP ranks disagree on the actual Prefill steps")
    return modules, samples, documents, traces


def run(args):
    modules = manifest(args.manifest, check_files=True)
    need(args.arm in modules["modules"], "Unknown arm")
    samples = read(args.samples)
    q.validate_samples(samples)
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=False)
    startup = workers(args.provenance, args.arm, modules["modules"][args.arm])
    (root / "provenance").mkdir()
    for row in startup:
        (root / "provenance" / f"rank-{row['rank']}.json").write_bytes((args.provenance / f"rank-{row['rank']}.json").read_bytes())
    (root / "modules-manifest.json").write_bytes(args.manifest.read_bytes())
    (root / "samples.json.gz").write_bytes(gzip.compress(q.encoded(samples), mtime=0))
    tag = "c4q-" + uuid4().hex
    entries = [{"sample": d["sample"], "request_id": "c4doc-" + uuid4().hex, "salt": uuid4().hex} for d in samples["documents"]]
    q.save(root / "manifest.json", {"model": q.MODEL, "arm": args.arm, "source_sha256": modules["modules"][args.arm],
                                    "concurrency": 4, "tag": tag, "requests": entries,
                                    "scope": "One observed quality wave after formal performance; not a latency comparison."})
    primary = None
    attempted = False
    try:
        rpc(args.base_url, root, "status", tag, startup, args.timeout)
        before = q.snapshot(args.base_url, root / "before.prom.gz")
        attempted = True
        rpc(args.base_url, root, "begin", tag, startup, args.timeout)
        barrier = threading.Barrier(5, timeout=30)

        def request(doc, entry):
            folder = root / f"doc-{doc['sample']}"
            folder.mkdir()
            try:
                barrier.wait()
                q.exchange(args.base_url, q.payload(doc["input_ids"], entry["request_id"], entry["salt"]), folder, args.timeout)
                q.scores(*q.read_exchange(folder))
                return None
            except Exception as exc:
                q.save(folder / "error.json", {"type": type(exc).__name__, "detail": str(exc)})
                return exc

        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = [pool.submit(request, doc, entry) for doc, entry in zip(samples["documents"], entries, strict=True)]
            try:
                barrier.wait()
            except BaseException:
                barrier.abort()
                raise
            failures = [error for job in jobs if (error := job.result()) is not None]
        need(not failures, f"{len(failures)} natural requests failed; all raw responses were retained")
    except BaseException as exc:
        primary = exc
        q.save(root / "error.json", {"type": type(exc).__name__, "detail": str(exc)})
        raise
    finally:
        if attempted:
            try:
                ends = rpc(args.base_url, root, "end", tag, startup, args.timeout)
                for row in ends:
                    (root / f"rank-{row['rank']}.jsonl.gz").write_bytes(gzip.compress(Path(row["path"]).read_bytes(), mtime=0))
            except Exception as exc:
                q.save(root / "end-error.json", {"type": type(exc).__name__, "detail": str(exc)})
                if primary is None:
                    raise
    deadline = time.monotonic() + 20
    while True:
        after = q.snapshot(args.base_url, root / "after.prom.gz")
        delta = {key: after[key] - before[key] for key in before}
        if delta == EXPECTED:
            break
        need(time.monotonic() < deadline and min(delta.values()) >= 0 and delta["local_compute"] <= EXPECTED["local_compute"]
             and delta["local_cache_hit"] == delta["external_kv_transfer"] == 0, f"Unexpected whole-wave prompt sources: {delta}")
        time.sleep(.25)
    _, _, documents, traces = read_arm(root, args.arm)
    q.save(root / "quality-wave.json", {"documents": [{k: v for k, v in row.items() if k != "text"} for row in documents],
                                       "workers": traces, "prompt_sources": delta})


def compare(args):
    lm, samples, left, lt = read_arm(args.baseline, "baseline")
    rm, other, right, rt = read_arm(args.candidate, CANDIDATE)
    need(lm == rm and samples == other, "The two arms used different modules or natural samples")
    for field in ("request_id", "salt", "response_id"):
        need(len({r[field] for r in left + right}) == 8, f"Reused natural request {field}")
    fallback = []
    for a, b in zip(lt, rt, strict=True):
        need(a["layers"] == b["layers"] and a["backend_sha256"] == b["backend_sha256"],
             "The two arms used different layer partitions or backend source")
        x, y = a["fallback_specializations"], b["fallback_specializations"]
        shared = x.keys() & y.keys()
        need(shared and all(x[key] == y[key] for key in shared), "A common non-target specialization changed")
        fallback.append({"rank": a["rank"], "common": len(shared), "control_only": len(x.keys() - y.keys()), "candidate_only": len(y.keys() - x.keys())})
    documents, all_rows = [], []
    for doc, a, b in zip(samples["documents"], left, right, strict=True):
        rows = []
        for block, (lo, hi) in enumerate(q.BLOCKS, 1):
            for pos, x, y in zip(range(lo, hi), a["nll"][block - 1], b["nll"][block - 1], strict=True):
                rows.append({"block": block, "position": pos, "token_id": doc["input_ids"][pos],
                             "baseline_nll": x, "candidate_nll": y, "candidate_minus_baseline_nll": y - x})
        first = next((i for i, (x, y) in enumerate(zip(a["generated_ids"], b["generated_ids"], strict=True)) if x != y), None)
        documents.append({"sample": doc["sample"], "input_sha256": doc["input_sha256"], "first_different_index": first,
                          "text_equal": a["text"] == b["text"], "greedy_ids": {CONTROL: a["generated_ids"], CANDIDATE: b["generated_ids"]},
                          "request_ids": {CONTROL: a["request_id"], CANDIDATE: b["request_id"]},
                          "response_ids": {CONTROL: a["response_id"], CANDIDATE: b["response_id"]},
                          "summary": q.nll_summary(rows), "per_token": rows})
        all_rows.extend(rows)
    different = sum(r["baseline_nll"] != r["candidate_nll"] for r in all_rows)
    greedy = sum(r["first_different_index"] is not None or not r["text_equal"] for r in documents)
    passed = len(all_rows) == 1024 and different == greedy == 0
    q.save(args.output, {"model": q.MODEL, "baseline": CONTROL, "candidate": CANDIDATE, "source_sha256": lm["modules"],
                         "gate": {"passed": passed, "gold_positions": len(all_rows), "different_gold_nll": different,
                                  "greedy_documents": len(documents), "different_greedy_documents": greedy},
                         "scope": "Four concurrent fixed windows. Actual scheduler steps are validated separately for each arm; their counts and order need not match.",
                         "target_positions": q.BLOCKS, "summary": q.nll_summary(all_rows), "documents": documents,
                         "workers": {CONTROL: lt, CANDIDATE: rt}, "common_fallback_checks": fallback})
    need(passed, "Exact concurrent natural-quality gate failed; all score and output differences were saved")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    take = modes.add_parser("run")
    take.add_argument("--base-url", required=True)
    take.add_argument("--samples", required=True, type=Path)
    take.add_argument("--manifest", required=True, type=Path)
    take.add_argument("--provenance", required=True, type=Path)
    take.add_argument("--arm", choices=("baseline", CANDIDATE), required=True)
    take.add_argument("--output-dir", required=True, type=Path)
    take.add_argument("--timeout", type=float, default=1200)
    pair = modes.add_parser("compare")
    pair.add_argument("--baseline", required=True, type=Path)
    pair.add_argument("--candidate", required=True, type=Path)
    pair.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    (run if args.command == "run" else compare)(args)
