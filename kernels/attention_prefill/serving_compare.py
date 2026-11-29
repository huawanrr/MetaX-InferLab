"""Run or pair the fixed 31B TP4 text workload on two separately launched services."""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
from statistics import median
import struct
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/serving"))
from scheduler_probe import CORPUS, post

MODEL = "gemma-4-31B-it"
INPUTS = (8192, 32768)
OUTPUT = 128
SHAPES = [(n, repeat) for n in INPUTS for repeat in range(4)]
SOURCES = ("local_compute", "local_cache_hit", "external_kv_transfer")


def utc():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def ids_hash(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def fixture(vocabulary, n, repeat):
    phase = "measured" if repeat else "warmup"
    rng = random.Random(f"inferlab-pd-v1/{n}:128:1/{phase}/{repeat}/0")
    return rng.choices(vocabulary, k=n)


def metrics(base, path):
    with urlopen(base + "/metrics", timeout=15) as res:
        raw = res.read()
    path.write_bytes(gzip.compress(raw, mtime=0))
    totals = {}
    config = []
    for line in raw.decode().splitlines():
        if line.startswith("vllm:cache_config_info{"):
            config.append(line)
        if line.startswith("vllm:prompt_tokens_by_source_total{"):
            source = re.search(r'source="([^"]+)"', line)[1]
            value = float(line.rsplit(" ", 1)[1])
            if source not in SOURCES or not value.is_integer() or value < 0:
                raise ValueError(f"Invalid prompt source counter: {line}")
            totals[source] = totals.get(source, 0) + int(value)
    if set(totals) != set(SOURCES) or not config or not all('enable_prefix_caching="True"' in l for l in config):
        raise ValueError("Missing prompt-source counters or prefix caching is not enabled")
    return totals


def parse_events(frames, prompt, row):
    ids, text, arrivals = [], [], []
    row.update(token_ids=ids, token_chunks_ms_and_count=arrivals, prompt_echo_seen=False, done=False)
    for elapsed_ms, wire in frames:
        if not wire.startswith(b"data:"):
            continue
        payload = wire[5:].strip()
        if payload == b"[DONE]":
            row["done"] = True
            break
        obj = json.loads(payload)
        if "error" in obj:
            raise ValueError(f"SSE error: {obj['error']}")
        if not obj.get("id") or obj["id"] != row.setdefault("response_id", obj["id"]):
            raise ValueError("Missing or inconsistent completion ID")
        if obj.get("usage") is not None:
            row["usage"] = obj["usage"]
        for choice in obj.get("choices", []):
            if choice["index"] != 0:
                raise ValueError("Unexpected completion choice")
            echoed = choice.get("prompt_token_ids")
            if echoed is not None:
                if echoed != prompt:
                    raise ValueError("Server returned different prompt token IDs")
                row["prompt_echo_seen"] = True
            tokens = choice.get("token_ids") or []
            if not isinstance(tokens, list) or any(type(t) is not int or t < 0 for t in tokens):
                raise ValueError("Invalid streamed choice.token_ids")
            if tokens:
                ids.extend(tokens)
                arrivals.append([elapsed_ms, len(tokens)])
            text.append(choice["text"])
            if choice.get("finish_reason") is not None:
                row["finish_reason"] = choice["finish_reason"]
    row["text"] = "".join(text)
    row["text_sha256"] = hashlib.sha256(row["text"].encode()).hexdigest()
    row["output_ids_sha256"] = ids_hash(ids)
    usage = row.get("usage", {})
    if (not row["done"] or row.get("finish_reason") != "length" or len(ids) != OUTPUT
            or usage.get("completion_tokens") != OUTPUT or usage.get("prompt_tokens") != len(prompt)):
        raise ValueError("Incomplete stream, unexpected finish reason or usage")
    if (usage.get("prompt_tokens_details") or {}).get("cached_tokens") not in (None, 0):
        raise ValueError("Usage reports cached prompt tokens")
    row["ttft_ms"] = arrivals[0][0]
    # For coalesced chunks the client cannot resolve individual decoder steps.
    row["first_to_last_chunk_ms"] = arrivals[-1][0] - arrivals[0][0]
    row["tpot_ms"] = (row["first_to_last_chunk_ms"] / (OUTPUT-1)
                      if all(count == 1 for _, count in arrivals) else None)


def stream(base, directory, request, row, timeout):
    wire = json.dumps(request, separators=(",", ":")).encode()
    (directory / "request.json.gz").write_bytes(gzip.compress(wire, mtime=0))
    req = Request(base + "/v1/completions", data=wire, headers={"Content-Type": "application/json"})
    frames = []
    row["started_utc"] = utc()
    start = time.perf_counter_ns()
    try:
        with urlopen(req, timeout=timeout) as response:
            for line in response:
                now = time.perf_counter_ns()
                frames.append(((now-start)/1e6, line))
                if line.startswith(b"data:") and line[5:].strip() == b"[DONE]":
                    break
            end = time.perf_counter_ns()
    except HTTPError as error:
        with error:
            detail = error.read()
        (directory / "http-error.bin").write_bytes(detail)
        raise RuntimeError(f"HTTP {error.code}: {detail[:2000]!r}") from error
    finally:
        row["ended_utc"] = utc()
        row["wall_ms"] = (end-start)/1e6 if "end" in locals() else (time.perf_counter_ns()-start)/1e6
        # Persist complete SSE and receipt times after the measured request.
        (directory / "response.sse.gz").write_bytes(gzip.compress(b"".join(l for _, l in frames), mtime=0))
        save(directory / "line-arrivals-ms.json", [ms for ms, _ in frames])
    parse_events(frames, request["prompt"], row)
    row["output_tokens_per_s"] = OUTPUT * 1000 / row["wall_ms"]


def wave(args, vocabulary, n, repeat):
    out = args.out / f"i{n}-r{repeat}"
    out.mkdir()
    prompt = fixture(vocabulary, n, repeat)
    req = {"model": MODEL, "prompt": prompt, "max_tokens": OUTPUT, "ignore_eos": True,
           "temperature": 0, "seed": 678, "add_special_tokens": False, "stream": True,
           "return_token_ids": True, "stream_options": {"include_usage": True},
           "cache_salt": uuid.uuid4().hex}
    row = {"inputs": n, "repeat": repeat, "phase": "measured" if repeat else "warmup",
           "prompt_ids_sha256": ids_hash(prompt), "cache_salt": req["cache_salt"], "errors": []}
    before = None
    try:
        before = metrics(args.base, out / "before.prom.gz")
        stream(args.base, out, req, row, args.timeout)
    except Exception as error:
        row["errors"].append(f"{type(error).__name__}: {error}")
    if before is not None:
        try:
            deadline = time.monotonic() + 20
            while True:
                after = metrics(args.base, out / "after.prom.gz")
                delta = {s: after[s]-before[s] for s in SOURCES}
                if sum(delta.values()) >= n or row["errors"] or time.monotonic() >= deadline:
                    break
                time.sleep(0.3)
            row["prompt_source_deltas"] = delta
            if delta != {"local_compute": n, "local_cache_hit": 0, "external_kv_transfer": 0}:
                raise ValueError(f"Unexpected prompt source deltas: {delta}")
        except Exception as error:
            row["errors"].append(f"{type(error).__name__}: {error}")
    save(out / "result.json", row)
    if row["errors"]:
        raise RuntimeError(f"{out.name}: " + " / ".join(row["errors"]))
    print(f"{out.name}: TTFT={row['ttft_ms']:.2f} ms, wall={row['wall_ms']:.2f} ms", flush=True)


def run(args):
    args.base = args.base.rstrip("/")
    args.out.mkdir(parents=True, exist_ok=False)
    try:
        with urlopen(args.base + "/v1/models", timeout=20) as res:
            models = json.load(res)
        save(args.out / "models.json", models)
        ctx = next(m["max_model_len"] for m in models["data"] if m["id"] == MODEL)
        if ctx < max(INPUTS)+OUTPUT:
            raise ValueError(f"Insufficient model context: {ctx}")
        with post(args.base + "/tokenize", {"model": MODEL, "prompt": CORPUS, "add_special_tokens": False}, 30) as res:
            vocab = json.load(res)["tokens"]
        if not vocab or any(type(t) is not int or t < 0 for t in vocab):
            raise ValueError("Invalid fixture vocabulary")
        save(args.out / "workload.json", {"arm": args.arm,
             "baseline_variant": getattr(args, "baseline_variant", "compat_tile16"), "model": MODEL, "vocab": vocab,
             "vocab_sha256": ids_hash(vocab), "started_utc": utc(), "concurrency": 1, "context": ctx,
             "profile": False, "request_seed": 678, "sampling_temperature": 0, "output_tokens": OUTPUT})
        for n, repeat in SHAPES:
            wave(args, vocab, n, repeat)
    except Exception as error:
        save(args.out / "error.json", {"utc": utc(), "error": f"{type(error).__name__}: {error}"})
        raise


def read_wave(directory, n, repeat, vocabulary):
    path = directory / f"i{n}-r{repeat}"
    row = json.loads((path / "result.json").read_bytes())
    request = json.loads(gzip.decompress((path / "request.json.gz").read_bytes()))
    if (row["errors"] or row["inputs"] != n or row["repeat"] != repeat
            or request["prompt"] != fixture(vocabulary, n, repeat)
            or ids_hash(request["prompt"]) != row["prompt_ids_sha256"]
            or request["cache_salt"] != row["cache_salt"]
            or row["prompt_source_deltas"] != dict(zip(SOURCES, (n, 0, 0)))):
        raise ValueError(f"Inconsistent input or metrics at {path}")
    frames = gzip.decompress((path / "response.sse.gz").read_bytes()).splitlines(keepends=True)
    arrivals = json.loads((path / "line-arrivals-ms.json").read_bytes())
    replay = {}
    parse_events(zip(arrivals, frames, strict=True), request["prompt"], replay)
    if any(replay[k] != row[k] for k in replay):
        raise ValueError(f"Saved response conflicts with raw SSE: {path}")
    # Cache salts are intentionally unique even between separately launched arms.
    return row, {k: v for k, v in request.items() if k != "cache_salt"}


def compare(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    dirs = (args.baseline, args.candidate)
    meta = [json.loads((d / "workload.json").read_bytes()) for d in dirs]
    candidate = meta[1]["arm"]
    if meta[0]["arm"] != "baseline" or candidate not in ("tile32", "blockm32", "blockm32_q2048", "pvacc_q2048", "warps8_q2048"):
        raise ValueError("Expected baseline followed by a supported candidate")
    control = "blockm32_q2048" if candidate in ("pvacc_q2048", "warps8_q2048") else "compat_tile16"
    if any(m.get("baseline_variant", "compat_tile16") != control for m in meta):
        raise ValueError("The selected candidate has the wrong baseline variant")
    delta_key = f"{candidate}_minus_baseline"
    for field in ("model", "vocab", "context", "profile", "concurrency", "request_seed",
                  "sampling_temperature", "output_tokens"):
        if meta[0][field] != meta[1][field]:
            raise ValueError(f"Arm mismatch: {field}")
    pairs, salts, summary = [], set(), {}
    for n, repeat in SHAPES:
        (a, body_a), (b, body_b) = [read_wave(d, n, repeat, meta[0]["vocab"]) for d in dirs]
        if body_a != body_b:
            raise ValueError(f"Different request settings at {n}, repeat {repeat}")
        for row in (a, b):
            if row["cache_salt"] in salts:
                raise ValueError(f"Reused cache salt at {n}, repeat {repeat}")
            salts.add(row["cache_salt"])
        left, right = a["token_ids"], b["token_ids"]
        first = next((i for i, (x, y) in enumerate(zip(left, right, strict=True)) if x != y), None)
        pair = {"inputs": n, "repeat": repeat, "phase": a["phase"], "prompt_ids_sha256": a["prompt_ids_sha256"],
                "ids_equal": left == right, "text_equal": a["text"] == b["text"], "first_different_index": first,
                "matching_positions": sum(x == y for x, y in zip(left, right, strict=True))}
        for field in ("ttft_ms", "wall_ms", "tpot_ms", "output_tokens_per_s"):
            pair[field] = {"baseline": a[field], candidate: b[field],
                           delta_key: None if None in (a[field], b[field]) else b[field]-a[field]}
        pairs.append(pair)
    for n in INPUTS:
        measured = [p for p in pairs if p["inputs"] == n and p["phase"] == "measured"]
        summary[str(n)] = {f: {arm: median(p[f][arm] for p in measured) for arm in
                               ("baseline", candidate, delta_key)}
                           for f in ("ttft_ms", "wall_ms", "tpot_ms", "output_tokens_per_s")
                           if all(p[f][delta_key] is not None for p in measured)}
    exact = all(p["ids_equal"] and p["text_equal"] for p in pairs)
    save(args.output, {"candidate_variant": candidate, "baseline_variant": control,
         "arm_order": [m["arm"] for m in sorted(meta, key=lambda m: m["started_utc"])],
         "order_design": "one block per arm; time/order effects are not separated", "pairs": pairs,
         "measured_medians": summary, "all_outputs_exact": exact, "formal_pairs": 6, "warmup_pairs": 2})
    # A greedy token divergence is a quality observation. Both requests can
    # still supply valid latency when length, cache counters and stream agree.
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    execute = sub.add_parser("run")
    execute.add_argument("--base", required=True)
    execute.add_argument("--arm", choices=("baseline", "tile32", "blockm32", "blockm32_q2048", "pvacc_q2048", "warps8_q2048"), required=True)
    execute.add_argument("--baseline-variant", choices=("compat_tile16", "blockm32_q2048"), default="compat_tile16")
    execute.add_argument("--out", type=Path, required=True)
    execute.add_argument("--timeout", type=int, default=600)
    pair = sub.add_parser("compare")
    pair.add_argument("--baseline", type=Path, required=True)
    pair.add_argument("--candidate", type=Path, required=True)
    pair.add_argument("--output", type=Path, required=True)
    parsed = parser.parse_args()
    raise SystemExit(run(parsed) if parsed.mode == "run" else compare(parsed))
