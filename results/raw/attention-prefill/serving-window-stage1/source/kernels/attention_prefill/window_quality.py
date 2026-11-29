"""Paired four-document quality and worker-launch evidence for one window launch change.

Use long_quality.py prepare for the shared input file. Run this client on the server
host, after timing, so it can preserve the raw worker JSONLs. Compare needs only
the two client directories and uses the standard library.
"""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import sys
import time
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent))
import long_quality as q
from window_prepare import CONTROL, HASHES, VARIANTS

SOURCES = {CONTROL: HASHES[CONTROL], **{name: variant.sha256 for name, variant in VARIANTS.items()}}
CHUNKS = (2048, 4096)


def need(test, message):
    if not test:
        raise ValueError(message)


def packed(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def receipts(folder, action, tag, arm):
    request, reply = q.read_exchange(folder / action, "/collective_rpc")
    need(request == q.rpc_body(action, tag), "Wrong observer request")
    rows = reply["results"]
    need(len(rows) == 4 and {r["rank"] for r in rows} == set(range(4))
         and len({r["pid"] for r in rows}) == 4, "Four distinct workers required")
    for r in rows:
        need(type(r["rank"]) is int and type(r["pid"]) is int and r["pid"] > 0 and
             (r["action"], r["tag"], r["source_sha256"]) == (action, tag, SOURCES[arm])
             and PurePosixPath(r["path"]).parts[-3:] == ("quality-trace", tag, f"rank-{r['rank']}.jsonl"),
             "Worker provenance, tag or trace path mismatch")
    return sorted(rows, key=lambda r: r["rank"])


def rpc(base, folder, action, tag, arm, timeout):
    path = folder / action
    path.mkdir()
    q.exchange(base, q.rpc_body(action, tag), path, min(timeout, 35), "/collective_rpc")
    return receipts(folder, action, tag, arm)


def trace(raw, first, last, arm):
    rows = [json.loads(line) for line in raw.splitlines()]
    begin, *calls, end = rows
    for field in ("rank", "pid", "tag", "source_sha256"):
        need(first[field] == last[field] and all(r[field] == first[field] for r in rows), "Trace identity changed")
    need(begin["kind"] == "begin" and end["kind"] == "end" and first["path"] == last["path"]
         and all(begin[k] == v for k, v in first.items()) and all(end[k] == v for k, v in last.items()),
         "Raw trace does not match RPC receipts")
    all_layers = set(begin["layers"])
    need(len(begin["layers"]) == len(all_layers) == 60, "Expected sixty distinct transformer layers")
    groups, signature = {}, Counter()
    for seq, row in enumerate(calls, 1):
        layer = row["layer"]
        shape = (row["max_q"], row["max_k"], row["head_dim"])
        nq, nk, dim = shape
        need(row["kind"] == "call" and "error" not in row and row["call"] == seq and layer in all_layers,
             "Missing call, invalid layer or worker exception")
        g = groups.setdefault(shape, {"calls": 0, "launches": 0, "layers": set(), "warps": Counter(),
                                      "stages": Counter(), "hashes": set()})
        g["layers"].add(layer)
        g["calls"] += 1
        need(len(row["launches"]) > 0, "Empty terminal launch list")
        prefill = nq == 2048
        window = prefill and dim == 256
        if prefill:
            need(nk in CHUNKS and dim in (256, 512) and len(row["launches"]) == 1 and row["num_seqs"] == 1,
                 "Unexpected full-chunk geometry")
            page, heads = (16, 4) if window else (32, 1)
            k = row["k"]
            need(row["q"]["shape"] == [2048, 8, dim] and row["q"]["stride"] == [8 * dim, dim, 1]
                 and k["shape"][0] > 0 and k["shape"][1:] == [page, heads, dim]
                 and k["stride"] == ([32768, 2048, 512, 1] if window else [32768, 1024, 1024, 1])
                 and k["dtype"] == row["q"]["dtype"] == "torch.bfloat16", "Unexpected BF16 Q/K tensor views")
        for launch in row["launches"]:
            kw, meta = dict(launch["kwargs"]), dict(launch["compiled"])
            digest = launch["compiled_hash"]
            need(re.fullmatch(r"[0-9a-f]{64}", digest) and "PV_ACCUMULATE" not in kw and
                 all(type(meta[k]) is int and meta[k] > 0 for k in ("num_warps", "num_stages")),
                 "Unexpected PV or missing compiler identity")
            g["launches"] += 1
            g["warps"][str(meta["num_warps"])] += 1
            g["stages"][str(meta["num_stages"])] += 1
            g["hashes"].add(digest)
            if prefill:
                explicit = {"num_warps": 8, "num_stages": 1} if not window else {}
                if window and arm != CONTROL:
                    variant = VARIANTS[arm]
                    explicit = {variant.parameter: variant.value}
                options = {"num_warps": 4, "num_stages": 3, **explicit}
                expected = (16, 8, 32, 16, 256, False) if window else (32, 4, 16, 32, 512, False)
                need(tuple(kw[k] for k in ("BLOCK_M", "BLOCK_Q", "TILE_SIZE", "BLOCK_SIZE", "HEAD_SIZE", "IS_3D")) == expected
                     and {key: kw[key] for key in options if key in kw} == explicit
                     and all(meta[key] == value for key, value in options.items())
                     and meta["num_ctas"] == 1 and meta["shared"] > 0
                     and launch["grid"] == ([257, 4] if window else [513, 1]), "Wrong target warp/stage/grid/geometry")
            if window:
                # Both launch options were checked above. Resource use and key may follow the one changed option.
                for key in ("num_warps", "num_stages"):
                    kw.pop(key, None)
                    del meta[key]
                del meta["shared"]
                digest = None
            signature[packed([shape, layer, row["num_seqs"], row["q"], row["k"], launch["grid"], kw, meta, digest])] += 1
    for dim, count in ((256, 50), (512, 10)):
        for nk in CHUNKS:
            g = groups.get((2048, nk, dim))
            need(g and g["calls"] == g["launches"] == len(g["layers"]) == count, "Missing or duplicated Prefill layers")
        need(groups[2048, 2048, dim]["layers"] == groups[2048, 4096, dim]["layers"], "Layers changed between chunks")
    need(groups[2048, 2048, 256]["layers"] | groups[2048, 2048, 512]["layers"] == all_layers,
         "Window and global sets do not cover the registered layers")
    s = last["summary"]
    need(s["errors"] == 0 and s["calls"] == len(calls) and s["launches"] == sum(g["launches"] for g in groups.values())
         and len(s["groups"]) == len(groups), "RPC counts conflict with individual launches")
    seen = set()
    for reported in s["groups"]:
        shape = tuple(reported[k] for k in ("max_q", "max_k", "head_dim"))
        g = groups[shape]
        need(shape not in seen and reported["calls"] == g["calls"] and reported["launches"] == g["launches"]
             and reported["errors"] == reported["pv_true"] == 0 and reported["pv_false"] == reported["pv_absent"] == g["launches"]
             and reported["layers"] == sorted(g["layers"]) and reported["distinct_layers"] == len(g["layers"])
             and reported["compiled_num_warps"] == dict(g["warps"]) and reported["compiled_hashes"] == sorted(g["hashes"]),
             "RPC group differs from raw kernel observations")
        seen.add(shape)
    return signature, {"rank": first["rank"], "pid": first["pid"], "raw_sha256": sha256(raw).hexdigest(),
                       "source_sha256": SOURCES[arm], "groups": [
                           {**group, "compiled_num_stages_from_launches": dict(groups[
                               (group["max_q"], group["max_k"], group["head_dim"])]["stages"])}
                           for group in s["groups"]]}


def raw_doc(folder, doc, tag, arm):
    need(not any((folder / f).exists() for f in ("error.json", "end-error.json")), "Failed document")
    req, response = q.read_exchange(folder)
    need(re.fullmatch(r"windowq-[0-9a-f]{32}", tag) and re.fullmatch(r"[0-9a-f]{32}", req["cache_salt"])
         and req == q.payload(doc["input_ids"], tag, req["cache_salt"]), "Input or sampling settings changed")
    counters = [q.counters(gzip.decompress((folder / f"{phase}.prom.gz").read_bytes())) for phase in ("before", "after")]
    need({k: counters[1][k] - v for k, v in counters[0].items()} == q.EXPECTED_METRICS, "Expected 4096 local, zero cached/external tokens")
    ticks = [json.loads((p / "http-timing.json").read_bytes())[key] for p in (folder / "begin", folder, folder / "end")
             for key in ("start_mono_ns", "end_mono_ns")]
    need(all(type(t) is int and t > 0 for t in ticks) and all(a < b for a, b in zip(ticks, ticks[1:])), "Unbracketed completion")
    starts, ends = (receipts(folder, action, tag, arm) for action in ("begin", "end"))
    layouts, evidence = [], []
    for first, last in zip(starts, ends, strict=True):
        sig, summary = trace(gzip.decompress((folder / f"rank-{first['rank']}.jsonl.gz").read_bytes()), first, last, arm)
        layouts.append(sig)
        evidence.append(summary)
    partitions = [{g["head_dim"]: tuple(g["layers"]) for g in r["groups"] if (g["max_q"], g["max_k"]) == (2048, 2048)}
                  for r in evidence]
    need(all(part == partitions[0] for part in partitions), "TP4 ranks disagree on window/global layer identities")
    return {**q.scores(req, response), "tag": tag, "salt": req["cache_salt"], "layouts": layouts, "workers": evidence}


def run(args):
    samples = json.loads(args.samples.read_bytes())
    q.validate_samples(samples)
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=False)
    (root / "samples.json.gz").write_bytes(gzip.compress(q.encoded(samples), mtime=0))
    tags = [f"windowq-{uuid4().hex}" for d in samples["documents"]]
    q.save(root / "manifest.json", {"model": q.MODEL, "arm": args.arm, "source_sha256": SOURCES[args.arm], "tags": tags})
    for doc, tag in zip(samples["documents"], tags, strict=True):
        folder = root / f"doc-{doc['sample']}"
        folder.mkdir()
        try:
            before = q.snapshot(args.base_url, folder / "before.prom.gz")
            primary = None
            try:
                rpc(args.base_url, folder, "begin", tag, args.arm, args.timeout)
                q.exchange(args.base_url, q.payload(doc["input_ids"], tag, uuid4().hex), folder, args.timeout)
                q.scores(*q.read_exchange(folder))
            except Exception as exc:
                primary = exc
                raise
            finally:
                try:
                    ends = rpc(args.base_url, folder, "end", tag, args.arm, args.timeout)
                    for r in ends:
                        raw = Path(r["path"]).read_bytes()
                        (folder / f"rank-{r['rank']}.jsonl.gz").write_bytes(gzip.compress(raw, mtime=0))
                except Exception as cleanup:
                    if primary is None:
                        raise
                    q.save(folder / "end-error.json", {"detail": str(cleanup)})
            deadline = time.monotonic() + 15
            while True:
                after = q.snapshot(args.base_url, folder / "after.prom.gz")
                delta = {k: after[k] - before[k] for k in before}
                if delta == q.EXPECTED_METRICS:
                    break
                if time.monotonic() >= deadline or delta["local_compute"] > q.LENGTH or min(delta.values()) < 0 or delta["local_cache_hit"] or delta["external_kv_transfer"]:
                    raise ValueError(f"Unexpected prompt source deltas: {delta}")
                time.sleep(.25)
            raw_doc(folder, doc, tag, args.arm)
        except Exception as exc:
            q.save(folder / "error.json", {"type": type(exc).__name__, "detail": str(exc)})
            raise


def read_arm(root, arm):
    manifest = json.loads((root / "manifest.json").read_bytes())
    samples = json.loads(gzip.decompress((root / "samples.json.gz").read_bytes()))
    q.validate_samples(samples)
    need(manifest["model"] == q.MODEL and manifest["arm"] == arm and manifest["source_sha256"] == SOURCES[arm],
         "Expected fresh global-W8 control and selected window candidate")
    rows = [raw_doc(root / f"doc-{doc['sample']}", doc, tag, arm) for doc, tag in zip(samples["documents"], manifest["tags"], strict=True)]
    need(len({tuple(w["pid"] for w in r["workers"]) for r in rows}) == 1, "Workers changed between documents")
    return samples, rows


def compare(args):
    candidate = json.loads((args.candidate / "manifest.json").read_bytes())["arm"]
    need(candidate in VARIANTS and getattr(args, "candidate_name", None) in (None, candidate),
         "Window candidate does not match the selected variant")
    samples, left = read_arm(args.baseline, CONTROL)
    other, right = read_arm(args.candidate, candidate)
    need(samples == other, "Different article windows")
    for key in ("tag", "salt", "response_id"):
        need(len({r[key] for r in left + right}) == 8, f"Non-unique {key}")
    docs, all_rows = [], []
    for d, a, b in zip(samples["documents"], left, right, strict=True):
        need(a["layouts"] == b["layouts"], "Non-target dispatch, tensor layout or target geometry differs between arms")
        rows = []
        for block, (lo, hi) in enumerate(q.BLOCKS):
            for i, x, y in zip(range(lo, hi), a["nll"][block], b["nll"][block], strict=True):
                rows.append({"block": block + 1, "position": i, "token_id": d["input_ids"][i], "baseline_nll": x,
                            "candidate_nll": y, "candidate_minus_baseline_nll": y - x})
        first = next((i for i, (x, y) in enumerate(zip(a["generated_ids"], b["generated_ids"], strict=True)) if x != y), None)
        docs.append({**{k: v for k, v in d.items() if k != "input_ids"}, "first_different_index": first,
                     "matching_prefix_length": q.OUTPUT if first is None else first,
                     "greedy_ids": {CONTROL: a["generated_ids"], candidate: b["generated_ids"]},
                     "request_ids": {CONTROL: a["tag"], candidate: b["tag"]},
                     "response_ids": {CONTROL: a["response_id"], candidate: b["response_id"]},
                     "workers": {CONTROL: a["workers"], candidate: b["workers"]},
                     "summary": q.nll_summary(rows), "block_summaries": [q.nll_summary(rows[:128]), q.nll_summary(rows[128:])], "per_token": rows})
        all_rows.extend(rows)
    gold_differences = sum(r["baseline_nll"] != r["candidate_nll"] for r in all_rows)
    greedy_differences = sum(d["first_different_index"] is not None for d in docs)
    passed = len(all_rows) == 1024 and len(docs) == 4 and gold_differences == greedy_differences == 0
    q.save(args.output, {"model": q.MODEL, "baseline": CONTROL, "candidate": candidate,
                         "source_sha256": {a: SOURCES[a] for a in (CONTROL, candidate)},
                         "gate": {"passed": passed, "gold_positions": len(all_rows), "different_gold_nll": gold_differences,
                                  "greedy_documents": len(docs), "different_greedy_documents": greedy_differences},
                         "parquet_sha256": samples["parquet_sha256"], "tokenizer_sha256": samples["tokenizer_sha256"],
                         "target_positions": q.BLOCKS, "summary": q.nll_summary(all_rows),
                         "block_summaries": [q.nll_summary([r for r in all_rows if r["block"] == n]) for n in (1, 2)],
                         "documents": docs})
    need(passed, "Exact long-quality gate failed; per-token scores and greedy outputs are saved")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    take = modes.add_parser("run")
    take.add_argument("--base-url", required=True)
    take.add_argument("--samples", required=True, type=Path)
    take.add_argument("--arm", choices=tuple(SOURCES), required=True)
    take.add_argument("--output-dir", required=True, type=Path)
    take.add_argument("--timeout", type=float, default=600)
    cmp = modes.add_parser("compare")
    cmp.add_argument("--baseline", required=True, type=Path)
    cmp.add_argument("--candidate", required=True, type=Path)
    cmp.add_argument("--candidate-name", choices=tuple(VARIANTS), help="Require this arm in the candidate manifest")
    cmp.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    (compare if args.command == "compare" else run)(args)
