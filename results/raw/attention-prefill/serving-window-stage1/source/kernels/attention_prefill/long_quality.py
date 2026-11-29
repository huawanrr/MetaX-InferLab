"""Prepare four WikiText windows and pair raw teacher-forced scores and greedy outputs from two 31B endpoints.

prepare uses pyarrow and tokenizers plus the pinned test parquet and local 31B tokenizer.json.
run and compare use the Python standard library. Run against an idle, dedicated HTTP endpoint.
"""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
from http.client import HTTPResponse, parse_headers
from io import BytesIO
import json
import math
from pathlib import Path
import re
import runpy
import socket
from statistics import mean
import time
from urllib.parse import urlsplit
from urllib.request import urlopen
from uuid import uuid4


HERE = Path(__file__).resolve()
CORPUS_FILE = HERE.parents[2] / "benchmarks/kv_cache/corpus/prepare.py"
CORPUS = runpy.run_path(str(CORPUS_FILE if CORPUS_FILE.is_file() else HERE.with_name("corpus_prepare.py")))
MODEL = "gemma-4-31B-it"
TOKENIZER_SHA = "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f"
CONTROL, CANDIDATE, WARPS8 = "blockm32_q2048", "pvacc_q2048", "warps8_q2048"
ARM_SHA = {CONTROL: "5890064c5a1c425598c9ff813cb18cc5a5d17579bb27e87076cc5c4fcc6070cf",
           CANDIDATE: "591e23ce7516a3f4a64bd1520d41f894256eeed359f418e57008aa0745274189",
           WARPS8: "d3e60b5b8fdf9002e5ed6f9cdf08950b5253c5a0ae5083f7174af5a8a2e2063b"}
LENGTH, OUTPUT = 4096, 64
BLOCKS = ((1920, 2048), (3968, 4096))  # zero-based gold positions, predicted by the preceding position
ARTICLES = {
    0: (32, 116, 5191, "9d7a72047bcfaf7c9f66736c75d8c5abcbca0b4a3bdd1bd456d011e202d49c40"),
    5: (1319, 1382, 4979, "0559282f8e32c3ed64a705dcfe22afdeeaad51a324fb0db5ed2bad46bacad95a"),
    9: (2594, 2726, 15754, "e4eb2a75df34c491fef1982b510bb205cb9e01d6e292897e90f4d9cf8d5f2cd7"),
    14: (3884, 4011, 7636, "10c0ba3c08bb4b0c66cabb987f4d7418f50bc599aa91ecd51709543c0ec45b4b"),
}
EXPECTED_METRICS = {"local_compute": LENGTH, "local_cache_hit": 0, "external_kv_transfer": 0}
COVERAGE = "Each request is bracketed by independent four-rank observer RPCs. The two full Prefill chunks each require ten distinct global layers per rank with the expected terminal launch flag."
WARP_COVERAGE = ("Each request requires two 2048-query chunks on ten global layers per rank. "
                 "Compiled metadata must report four warps on the control and eight on the candidate. "
                 "Each chunk must also show fifty distinct window layers at four compiled warps. "
                 "The comparison pairs all other observed launch groups by rank, shape, layers and compiled warp counts.")


def encoded(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def save(path, obj):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(obj, out, ensure_ascii=False, allow_nan=False, indent=2)
        out.write("\n")


def valid_ids(ids, count):
    return isinstance(ids, list) and len(ids) == count and all(type(x) is int and 0 <= x < 2**32 for x in ids)


def validate_samples(samples):
    if (samples["parquet_sha256"] != CORPUS["PARQUET_SHA"] or samples["revision"] != CORPUS["REVISION"]
            or samples["tokenizer_sha256"] != TOKENIZER_SHA or samples["source"] != CORPUS["URL"]
            or samples["special_tokens_added"] is not False or [d["sample"] for d in samples["documents"]] != list(ARTICLES)):
        raise ValueError("Expected the pinned WikiText dataset, tokenizer and four ordered documents")
    for d in samples["documents"]:
        lo, hi, count, digest = ARTICLES[d["sample"]]
        if (d["article_rows"] != [lo, hi] or d["article_tokens"] != count or d["article_sha256"] != digest
                or d["offset"] != (count - LENGTH) // 2 or not valid_ids(d["input_ids"], LENGTH)
                or CORPUS["tokens_sha"](d["input_ids"]) != d["input_sha256"]):
            raise ValueError(f"Invalid source or token window for document {d['sample']}")


def prepare(args):
    import pyarrow.parquet as parquet
    import tokenizers

    tokenizer_file = args.model_dir / "tokenizer.json"
    if (sha256(args.parquet.read_bytes()).hexdigest() != CORPUS["PARQUET_SHA"]
            or sha256(tokenizer_file.read_bytes()).hexdigest() != TOKENIZER_SHA):
        raise ValueError("Unexpected source parquet or 31B tokenizer SHA256")
    tokenizer = tokenizers.Tokenizer.from_file(str(tokenizer_file))
    rows = parquet.read_table(args.parquet, columns=["text"])["text"].to_pylist()
    articles = {(a, b): body for a, b, body in CORPUS["articles"](rows)}
    docs = []
    for sample, (lo, hi, count, digest) in ARTICLES.items():
        body = articles[lo, hi]
        ids = tokenizer.encode(body, add_special_tokens=False).ids
        if sha256(body.encode()).hexdigest() != digest or len(ids) != count:
            raise ValueError(f"Article text or tokenizer output differs at rows {lo}–{hi}")
        offset = (count - LENGTH) // 2
        window = ids[offset:offset + LENGTH]
        docs.append({"sample": sample, "article_rows": [lo, hi], "article_tokens": count, "article_sha256": digest,
                     "offset": offset, "input_ids": window, "input_sha256": CORPUS["tokens_sha"](window)})
    samples = {"source": CORPUS["URL"], "revision": CORPUS["REVISION"], "parquet_sha256": CORPUS["PARQUET_SHA"],
               "tokenizer_sha256": TOKENIZER_SHA, "tokenizers_version": tokenizers.__version__,
               "special_tokens_added": False, "documents": docs}
    validate_samples(samples)
    save(args.output, samples)


def payload(ids, tag, salt):
    return {"model": MODEL, "prompt": ids, "max_tokens": OUTPUT, "temperature": 0, "seed": 1751,
            "ignore_eos": True, "add_special_tokens": False, "return_token_ids": True,
            "prompt_logprobs": 1, "stream": False, "request_id": tag, "cache_salt": salt}


def header_id(body, route):
    return body["request_id"] if route == "/v1/completions" else body["kwargs"]["tag"] + "-" + body["kwargs"]["action"]


def exchange(base, body, folder, timeout, route="/v1/completions"):
    url = urlsplit(base)
    if url.scheme != "http" or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError("Use the dedicated HTTP endpoint, for example http://127.0.0.1:18423")
    data = encoded(body)
    target = url.path.rstrip("/") + route
    headers = (f"POST {target} HTTP/1.1\r\nHost: {url.netloc}\r\nContent-Type: application/json\r\n"
               f"Content-Length: {len(data)}\r\nX-Request-Id: {header_id(body, route)}\r\n"
               "Accept: application/json\r\nAccept-Encoding: identity\r\nConnection: close\r\n\r\n")
    wire = headers.encode("ascii") + data
    (folder / "request.http.gz").write_bytes(gzip.compress(wire, mtime=0))
    # Archive the wire bytes before interpreting the status, JSON or transfer framing.
    start = time.monotonic_ns()
    try:
        with gzip.open(folder / "response.http.gz", "xb") as out:
            with socket.create_connection((url.hostname, url.port or 80), timeout=timeout) as conn:
                conn.sendall(wire)
                while chunk := conn.recv(65536):
                    out.write(chunk)
    finally:
        save(folder / "http-timing.json", {"start_mono_ns": start, "end_mono_ns": time.monotonic_ns()})


def snapshot(base, destination):
    with urlopen(base.rstrip("/") + "/metrics", timeout=15) as response:
        raw = response.read()
    destination.write_bytes(gzip.compress(raw, mtime=0))
    return counters(raw)


def counters(raw):
    seen, config = {}, []
    for line in raw.decode().splitlines():
        if line.startswith("vllm:cache_config_info{"):
            tags = dict(re.findall(r'(\w+)="([^"]*)"', line.split("}", 1)[0]))
            if tags.get("engine") == "0" and tags.get("model_name", MODEL) == MODEL:
                config.append(tags.get("enable_prefix_caching"))
        if not line.startswith("vllm:prompt_tokens_by_source_total{"):
            continue
        labels, value = line.rsplit("}", 1)
        tags = dict(re.findall(r'(\w+)="([^"]*)"', labels))
        if tags.get("model_name") != MODEL:
            continue
        key = (tags["engine"], tags["source"])
        value = float(value)
        if key in seen or key[1] not in EXPECTED_METRICS or not value.is_integer() or value < 0:
            raise ValueError("Invalid or duplicate prompt-source series")
        seen[key] = int(value)
    if config != ["True"] or set(seen) != {("0", source) for source in EXPECTED_METRICS}:
        raise ValueError("Expected prefix caching enabled and three source counters for the single TP4 engine")
    return {key[1]: count for key, count in seen.items()}


class SavedResponse:
    def __init__(self, raw):
        self.reader = BytesIO(raw)

    def makefile(self, *args):
        return self.reader


def read_exchange(folder, route="/v1/completions"):
    wire = BytesIO(gzip.decompress((folder / "request.http.gz").read_bytes()))
    request_line = wire.readline().decode("ascii").split()
    headers = parse_headers(wire)
    body = wire.read()
    if (len(request_line) != 3 or request_line[0] != "POST" or not request_line[1].endswith(route)
            or len(body) != int(headers["Content-Length"])):
        raise ValueError("Invalid saved completion request")
    req = json.loads(body)
    if headers["X-Request-Id"] != header_id(req, route):
        raise ValueError("Request ID differs between headers and body")
    response = HTTPResponse(SavedResponse(gzip.decompress((folder / "response.http.gz").read_bytes())))
    response.begin()
    data = response.read()
    if response.status != 200:
        raise ValueError(f"{route} returned HTTP {response.status}")
    return req, json.loads(data)


def rpc_body(action, tag):
    return {"method": "inferlab_quality_trace", "kwargs": {"action": action, "tag": tag}, "timeout": 30}


def warp_layout(groups, arm):
    """Validate the measured specialization and retain comparable per-group metadata."""
    layout = {}
    window_layers = {}
    global_layers = {}
    for g in groups:
        shape = (g["max_q"], g["max_k"], g["head_dim"])
        histogram = g.get("compiled_num_warps")
        if (not isinstance(histogram, dict) or not histogram
                or any(not re.fullmatch(r"[1-9][0-9]*", k) or type(n) is not int or n <= 0
                       for k, n in histogram.items()) or sum(histogram.values()) != g["launches"]):
            raise ValueError("Each launch needs a known compiled warp count")
        if g["pv_absent"] != g["launches"]:
            raise ValueError("The narrow-M32 and warps8 sources omit the PV_ACCUMULATE argument")
        target = shape[0] == 2048 and shape[2] == 512
        if target and histogram != {("8" if arm == WARPS8 else "4"): g["launches"]}:
            raise ValueError(f"Wrong compiled warp count for {arm} global Prefill")
        if target:
            global_layers[shape[1]] = set(g["layers"])
        if shape[0] == 2048 and shape[2] == 256:
            layers = set(g["layers"])
            if (g["calls"] != 50 or g["launches"] != 50 or g["distinct_layers"] != 50 or
                    len(layers) != 50 or histogram != {"4": 50}):
                raise ValueError("Each window Prefill chunk needs fifty distinct layers at four compiled warps")
            window_layers[shape[1]] = layers
        if shape in layout:
            raise ValueError("Duplicate observer shape")
        # Only the warp count of the two target groups may differ between the arms.
        layout[shape] = (sorted(g["layers"]), g["calls"], g["launches"], None if target else histogram)
    chunks = {2048, 4096}
    if (set(window_layers) != chunks or set(global_layers) != chunks or
            window_layers[2048] != window_layers[4096] or
            any(window_layers[k] & global_layers[k] for k in chunks)):
        raise ValueError("Both full chunks must cover the same fifty window layers, disjoint from the ten global layers")
    return layout


def rpc_receipt(folder, action, tag, arm):
    req, res = read_exchange(folder / action, "/collective_rpc")
    if req != rpc_body(action, tag):
        raise ValueError("Observer method, action or tag mismatch")
    results = res["results"]
    if not isinstance(results, list) or len(results) != 4:
        raise ValueError("Missing four worker RPC receipts")
    ranks, layer_sets = {}, set()
    for row in results:
        rank = row["rank"]
        if (type(rank) is not int or rank not in range(4) or rank in ranks or row["action"] != action or row["tag"] != tag
                or type(row["pid"]) is not int or row["pid"] <= 0 or not row["path"] or row["source_sha256"] != ARM_SHA[arm]):
            raise ValueError("Wrong worker identity or source in observer receipt")
        if action == "end":
            summary = row["summary"]
            targets = {}
            if (summary["errors"] != 0 or any(type(summary[k]) is not int
                    or summary[k] != sum(g[k] for g in summary["groups"]) for k in ("calls", "launches", "errors"))):
                raise ValueError("Incomplete observer totals or worker errors")
            for group in summary["groups"]:
                expected = group["max_q"] == 2048 and group["head_dim"] == 512
                counts = ("calls", "launches", "errors", "pv_true", "pv_false", "pv_absent", "distinct_layers")
                if (any(type(group[k]) is not int or group[k] < 0 for k in counts)
                        or group["distinct_layers"] != len(group["layers"]) or len(set(group["layers"])) != len(group["layers"])
                        or group["pv_true"] + group["pv_false"] != group["launches"] or group["pv_absent"] > group["pv_false"]
                        or group["pv_true"] != (group["launches"] if expected and arm == CANDIDATE else 0)):
                    raise ValueError("PV flag differs from expected layer/chunk")
                if expected:
                    if (group["max_k"] in targets or group["calls"] != 10 or group["launches"] != 10
                            or group["distinct_layers"] != 10 or len(set(group["layers"])) != 10
                            or not group["compiled_hashes"] or not all(isinstance(h, str) and h for h in group["compiled_hashes"])
                            or group["pv_absent"] != (0 if arm == CANDIDATE else 10)):
                        raise ValueError("Missing ten observed global-layer launches in a full chunk")
                    targets[group["max_k"]] = set(group["layers"])
            if set(targets) != {2048, 4096} or targets[2048] != targets[4096]:
                raise ValueError("Both full Prefill chunks must cover the same ten global layers")
            if arm == WARPS8:
                warp_layout(summary["groups"], arm)
            layer_sets.add(frozenset(targets[2048]))
        ranks[rank] = row
    if len({row["pid"] for row in results}) != 4:
        raise ValueError("Observer receipts do not identify four distinct processes")
    if action == "end" and len(layer_sets) != 1:
        raise ValueError("TP4 worker receipts cover different global layers")
    return ranks


def rpc(base, folder, action, tag, arm, timeout):
    (folder / action).mkdir()
    exchange(base, rpc_body(action, tag), folder / action, min(timeout, 35), "/collective_rpc")
    return rpc_receipt(folder, action, tag, arm)


def scores(req, response):
    choices = response.get("choices", [])
    if response.get("model") != MODEL or not response.get("id") or len(choices) != 1:
        raise ValueError("Missing completion ID or unexpected model/choices")
    choice = choices[0]
    usage, ids, generated = response["usage"], req["prompt"], choice["token_ids"]
    if (choice["index"] != 0 or not valid_ids(choice["prompt_token_ids"], LENGTH)
            or choice["prompt_token_ids"] != ids or not valid_ids(generated, OUTPUT)
            or choice["finish_reason"] != "length" or [usage[k] for k in ("prompt_tokens","completion_tokens","total_tokens")]
            != [LENGTH, OUTPUT, LENGTH + OUTPUT]):
        raise ValueError("Input echo, greedy output length, finish reason or usage mismatch")
    distributions = choice["prompt_logprobs"]
    if not isinstance(distributions, list) or len(distributions) != LENGTH:
        raise ValueError("Missing per-position prompt probability distributions")
    gold = [None]
    for pos in range(1, LENGTH):
        dist = distributions[pos]
        raw = dist.get(str(ids[pos])) if isinstance(dist, dict) else None
        lp = raw.get("logprob") if isinstance(raw, dict) else raw
        if type(lp) not in (float, int) or not math.isfinite(lp) or lp > 0:
            raise ValueError(f"Invalid or missing gold logprob at zero-based position {pos}")
        gold.append(-lp)
    return {"response_id": response["id"], "generated_ids": generated,
            "nll": [[gold[p] for p in range(lo, hi)] for lo, hi in BLOCKS]}


def arm_record(root, doc, entry, arm):
    folder = root / f"doc-{doc['sample']}"
    if (folder / "error.json").exists() or (folder / "end-error.json").exists():
        raise ValueError("Cannot include a failed request in a paired comparison")
    req, response = read_exchange(folder)
    if (not re.fullmatch(r"[0-9a-f]{32}", req["cache_salt"]) or not re.fullmatch(r"longq-[0-9a-f]{32}", req["request_id"])
            or req != payload(doc["input_ids"], entry["request_id"], req["cache_salt"])):
        raise ValueError("Request body differs from the pinned input or sampling contract")
    before, after = [counters(gzip.decompress((folder / f"{name}.prom.gz").read_bytes())) for name in ("before", "after")]
    if {k: after[k] - before[k] for k in before} != EXPECTED_METRICS:
        raise ValueError("Expected exactly 4096 locally computed prompt tokens, with zero cached/external tokens")
    timing = [json.loads((p / "http-timing.json").read_bytes()) for p in (folder / "begin", folder, folder / "end")]
    ticks = [t[k] for t in timing for k in ("start_mono_ns", "end_mono_ns")]
    if not all(type(x) is int and x > 0 for x in ticks) or any(a >= b for a,b in zip(ticks,ticks[1:])):
        raise ValueError("Observer RPC calls do not bracket the completion")
    first, last = [rpc_receipt(folder, a, req["request_id"], arm) for a in ("begin", "end")]
    for rank, row in first.items():
        if any(row[k] != last[rank][k] for k in ("pid", "path", "source_sha256")):
            raise ValueError("Observer begin/end worker provenance differs")
    return {**scores(req, response), "request_id": req["request_id"], "salt": req["cache_salt"],
            "worker_receipts": [last[i] for i in range(4)]}


def run(args):
    samples = json.loads(args.samples.read_bytes())
    validate_samples(samples)
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=False)
    (root / "samples.json.gz").write_bytes(gzip.compress(encoded(samples), mtime=0))
    entries = [{"sample": d["sample"], "request_id": f"longq-{uuid4().hex}"} for d in samples["documents"]]
    save(root / "manifest.json", {"model": MODEL, "arm": args.arm, "requests": entries,
                                  "target_positions": BLOCKS, "coverage": WARP_COVERAGE if args.arm == WARPS8 else COVERAGE})
    for doc, entry in zip(samples["documents"], entries, strict=True):
        folder = root / f"doc-{doc['sample']}"
        folder.mkdir()
        try:
            before = snapshot(args.base_url, folder / "before.prom.gz")
            tag = entry["request_id"]
            primary = None
            try:
                rpc(args.base_url, folder, "begin", tag, args.arm, args.timeout)
                exchange(args.base_url, payload(doc["input_ids"], tag, uuid4().hex), folder, args.timeout)
                req, response = read_exchange(folder)
                scores(req, response)
            except Exception as error:
                primary = error
                raise
            finally:
                try:
                    rpc(args.base_url, folder, "end", tag, args.arm, args.timeout)
                except Exception as error:
                    if primary is None:
                        raise
                    save(folder / "end-error.json", {"detail": str(error)})
                    primary.add_note(f"Observer end also failed: {error}")
            deadline = time.monotonic() + 15
            while True:
                after = snapshot(args.base_url, folder / "after.prom.gz")
                delta = {k: after[k] - before[k] for k in before}
                if delta == EXPECTED_METRICS:
                    break
                if (time.monotonic() >= deadline or delta["local_compute"] > LENGTH or min(delta.values()) < 0
                        or delta["local_cache_hit"] or delta["external_kv_transfer"]):
                    raise ValueError(f"Unexpected prompt-source deltas {delta}")
                time.sleep(0.25)
            arm_record(root, doc, entry, args.arm)
        except Exception as error:
            save(folder / "error.json", {"type": type(error).__name__, "detail": str(error)})
            raise


def quantiles(values):
    ordered = sorted(values)
    result = {}
    for label, fraction in (("p50", .50), ("p95", .95), ("p99", .99), ("max", 1.0)):
        f = (len(ordered) - 1) * fraction
        i = math.floor(f)
        result[label] = ordered[i] + (f - i) * (ordered[math.ceil(f)] - ordered[i])
    return result


def nll_summary(rows):
    delta = [r["candidate_minus_baseline_nll"] for r in rows]
    return {"positions": len(rows), "baseline_mean_nll": mean(r["baseline_nll"] for r in rows),
            "candidate_mean_nll": mean(r["candidate_nll"] for r in rows), "mean_delta_nll": mean(delta),
            "mean_absolute_delta_nll": mean(map(abs, delta)), "absolute_delta_nll": quantiles(list(map(abs, delta)))}


def read_arm(root, arm):
    samples = json.loads(gzip.decompress((root / "samples.json.gz").read_bytes()))
    validate_samples(samples)
    manifest = json.loads((root / "manifest.json").read_bytes())
    if (manifest["model"] != MODEL or manifest["arm"] != arm or manifest["target_positions"] != [list(b) for b in BLOCKS]
            or [r["sample"] for r in manifest["requests"]] != list(ARTICLES)):
        raise ValueError("Invalid arm manifest")
    records = [arm_record(root, d, e, arm) for d, e in zip(samples["documents"], manifest["requests"], strict=True)]
    if len({tuple(w["pid"] for w in r["worker_receipts"]) for r in records}) != 1:
        raise ValueError("TP4 worker processes changed between documents")
    return samples, records


def compare(args):
    candidate = json.loads((args.candidate / "manifest.json").read_bytes())["arm"]
    if candidate not in (CANDIDATE, WARPS8):
        raise ValueError("Expected a PV or warps8 candidate paired with narrow M32")
    samples, left = read_arm(args.baseline, CONTROL)
    other, right = read_arm(args.candidate, candidate)
    if samples != other:
        raise ValueError("Different document/tokenizer manifests or input IDs between arms")
    for field in ("salt", "request_id", "response_id"):
        counts = Counter(r[field] for r in left + right)
        if len(counts) != 8 or max(counts.values()) != 1:
            raise ValueError(f"Reused {field}")
    docs, all_rows = [], []
    for doc, a, b in zip(samples["documents"], left, right, strict=True):
        if candidate == WARPS8:
            for control, trial in zip(a["worker_receipts"], b["worker_receipts"], strict=True):
                original = warp_layout(control["summary"]["groups"], CONTROL)
                observed = warp_layout(trial["summary"]["groups"], WARPS8)
                if control["rank"] != trial["rank"] or original != observed:
                    raise ValueError("Mismatch in paired layers, launch counts or fallback compiled warp counts")
        rows = []
        for block, (lo, hi) in enumerate(BLOCKS):
            for pos, la, lb in zip(range(lo, hi), a["nll"][block], b["nll"][block], strict=True):
                rows.append({"block": block + 1, "position": pos, "token_id": doc["input_ids"][pos],
                             "baseline_nll": la, "candidate_nll": lb, "candidate_minus_baseline_nll": lb - la})
        first = next((i for i,(x,y) in enumerate(zip(a["generated_ids"], b["generated_ids"], strict=True)) if x != y), None)
        docs.append({**{k:v for k,v in doc.items() if k != "input_ids"},
                     "request_ids": {CONTROL: a["request_id"], candidate: b["request_id"]},
                     "response_ids": {CONTROL: a["response_id"], candidate: b["response_id"]},
                     "observer_ranks": {CONTROL: a["worker_receipts"], candidate: b["worker_receipts"]},
                     "greedy_ids": {CONTROL: a["generated_ids"], candidate: b["generated_ids"]},
                     "first_different_index": first, "matching_prefix_length": OUTPUT if first is None else first,
                     "summary": nll_summary(rows), "block_summaries": [nll_summary(rows[:128]), nll_summary(rows[128:])],
                     "per_token": rows})
        all_rows.extend(rows)
    save(args.output, {"model": MODEL, "baseline": CONTROL, "candidate": candidate, "source": samples["source"],
                       "parquet_sha256": samples["parquet_sha256"], "tokenizer_sha256": TOKENIZER_SHA,
                       "coverage": WARP_COVERAGE if candidate == WARPS8 else COVERAGE,
                       "scope": "Four fixed WikiText documents; natural-log units per gold token.",
                       "target_positions": BLOCKS, "summary": nll_summary(all_rows),
                       "block_summaries": [nll_summary([r for r in all_rows if r["block"] == b]) for b in (1,2)],
                       "documents": docs})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    prep = modes.add_parser("prepare", help="Requires pyarrow, tokenizers, and the pinned WikiText test parquet")
    prep.add_argument("--parquet", type=Path, required=True, help=f"Existing file from {CORPUS['URL']}")
    prep.add_argument("--model-dir", type=Path, default=Path("/data/models/gemma-4-31B-it"))
    prep.add_argument("--output", type=Path, required=True)
    take = modes.add_parser("run", help="One HTTP request per document; new output directory required")
    take.add_argument("--samples", type=Path, required=True)
    take.add_argument("--arm", choices=tuple(ARM_SHA), required=True)
    take.add_argument("--base-url", required=True)
    take.add_argument("--output-dir", type=Path, required=True)
    take.add_argument("--timeout", type=float, default=600)
    pair = modes.add_parser("compare", help="Recompute from raw HTTP and Prometheus records")
    pair.add_argument("--baseline", type=Path, required=True)
    pair.add_argument("--candidate", type=Path, required=True)
    pair.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    {"prepare":prepare, "run":run, "compare":compare}[args.command](args)
