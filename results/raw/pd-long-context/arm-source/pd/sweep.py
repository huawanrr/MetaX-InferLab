"""Measure exact-length streaming requests on TP4 or Mooncake 2P2D."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
import struct
import sys
import time
from types import SimpleNamespace
from urllib.request import urlopen
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "serving"))
from scheduler_probe import CORPUS, percentiles, post, stream_request

ALL_CASES = [f"{i}:{o}:{c}" for i in (2048, 8192, 32768)
             for o in (128, 512) for c in (1, 4)]
SOURCES = {"local_compute", "local_cache_hit", "external_kv_transfer"}


def save(path, data):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def metrics(base):
    with urlopen(base + "/metrics", timeout=20) as response:
        lines = response.read().decode().splitlines()
    values = {}
    selected = [line for line in lines if line.startswith("vllm:prompt_tokens_by_source_total{")]
    if not selected:
        raise ValueError("Missing prompt source counters")
    for line in selected:
        source = re.search(r'source="([^"]+)"', line)[1]
        if source not in SOURCES:
            raise ValueError(f"Unknown prompt-token source {source}")
        values[source] = values.get(source, 0) + int(float(line.rsplit(" ", 1)[1]))
    if set(values) != SOURCES:
        raise ValueError(f"Missing source labels at {base}: {SOURCES - values.keys()}")
    return {"values": values, "prometheus": selected}


def read_events(directory, start, end):
    events = []
    for path in sorted(directory.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            if start <= event["clock_ns"] <= end:
                events.append(event)
    return sorted(events, key=lambda row: row["clock_ns"])


def producer_events(events):
    return [e for e in events if e["kind"] == "transfer" and e["role"] == "kv_producer"]


def benchmark_wave(args, name, case, phase, repeat, vocabulary, tag):
    inputs, outputs, concurrency = case
    destinations = {"decode": args.decode}
    if args.prefill:
        destinations["prefill"] = args.prefill
    before = {role: metrics(base) for role, base in destinations.items()}
    options = SimpleNamespace(model=args.model, output_tokens=outputs, seed=678, timeout=args.timeout)
    prepared = []
    for slot in range(concurrency):
        rng = random.Random(f"inferlab-pd-v1/{name}/{phase}/{repeat}/{slot}")
        ids = rng.choices(vocabulary, k=inputs)
        sha = hashlib.sha256(struct.pack(f"<{inputs}I", *ids)).hexdigest()
        prepared.append((ids, sha, f"pd-{tag}-{name}-{phase}-{repeat}-{slot}"))

    def request(item):
        ids, sha, salt = item
        return {"prompt_sha256": sha, **stream_request(args.base, options, ids, salt)}

    start = time.monotonic_ns()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        rows = list(pool.map(request, prepared))
    end = time.monotonic_ns()
    wall = (end - start) / 1e9
    # Prometheus updates can appear slightly after the last SSE chunk.
    expected = inputs * concurrency
    deadline = time.monotonic() + 15
    while True:
        after = {role: metrics(base) for role, base in destinations.items()}
        deltas = {role: {key: current["values"][key] - before[role]["values"][key]
                         for key in SOURCES} for role, current in after.items()}
        if (all(sum(d.values()) >= expected for d in deltas.values())
                or not all(r["ok"] for r in rows) or time.monotonic() >= deadline):
            break
        time.sleep(0.2)
    record = {"case": name, "phase": phase, "repeat": repeat, "wall_s": wall,
              "start_mono_ns": start, "end_mono_ns": end,
              "before": before, "after": after, "prompt_source_deltas": deltas, "requests": rows}
    correct = all(r["ok"] for r in rows)
    valid_counters = all(sum(d.values()) == expected and min(d.values()) >= 0 for d in deltas.values())
    dec = deltas["decode"]
    if args.prefill:
        events = read_events(args.events, start, end)
        tx = producer_events(events)
        total_bytes = sum(e["bytes"] for e in tx)
        duration = sum(e["duration_s"] for e in tx)
        rank_requests = {rank: sorted({request for e in tx if e["rank"] == rank
                                       for request in e["request_hashes"]}) for rank in (0, 1)}
        complete_producer_ranks = (set(e["rank"] for e in tx) == {0, 1}
                                   and len(rank_requests[0]) == concurrency
                                   and rank_requests[0] == rank_requests[1]
                                   and all(e["bytes"] > 0 and e["duration_s"] > 0
                                           and e["descriptors"] > 0 and e["request_hashes"] for e in tx))
        record["connector"] = {
            "events": events, "success_rank_events": len(tx), "bytes": total_bytes,
            "producer_rank_request_hashes": rank_requests,
            "duration_sum_s": duration, "bytes_per_event_second_GiB_s":
                total_bytes / (2**30 * duration) if duration else None}
        valid_counters &= (dec["external_kv_transfer"] == expected and dec["local_compute"] == 0
                           and deltas["prefill"]["local_compute"] == expected and total_bytes > 0
                           and duration > 0 and complete_producer_ranks
                           and all(e["kind"] == "transfer" for e in events))
    else:
        valid_counters &= dec["local_compute"] == expected
    record["accepted"] = correct and valid_counters
    return record


def summarize(waves):
    result = {}
    for name in dict.fromkeys(w["case"] for w in waves):
        group = [w for w in waves if w["case"] == name and w["phase"] == "measured" and w["accepted"]]
        if not group:
            continue
        rows = [r for w in group for r in w["requests"]]
        itls = [t for r in rows for t in (r["itl_ms"] or [])]
        item = {"accepted_waves": len(group), "requests": len(rows),
                "ttft_ms": percentiles([r["ttft_ms"] for r in rows]),
                "tpot_ms": percentiles([r["tpot_ms"] for r in rows]),
                "e2e_ms": percentiles([r["e2el_ms"] for r in rows]),
                "itl_ms": percentiles(itls), "requests_with_single_token_chunks": sum(r["itl_ms"] is not None for r in rows),
                "output_tokens_s_wave_median": statistics.median(
                    sum(r["usage"]["completion_tokens"] for r in w["requests"]) / w["wall_s"] for w in group)}
        if "connector" in group[0]:
            tx = [e for w in group for e in producer_events(w["connector"]["events"])]
            item.update(connector_rank_events=len(tx), connector_bytes=sum(e["bytes"] for e in tx),
                        connector_rank_event_duration_ms=percentiles([1000 * e["duration_s"] for e in tx]),
                        connector_GiB_per_event_second=sum(e["bytes"] for e in tx) /
                        (2**30 * sum(e["duration_s"] for e in tx)))
        result[name] = item
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="public TP4 or proxy endpoint")
    parser.add_argument("--decode", required=True, help="actual engine endpoint for metrics and tokenization")
    parser.add_argument("--prefill", help="producer engine endpoint for PD")
    parser.add_argument("--events", type=Path, help="worker connector event directory for PD")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--cases", nargs="+", default=ALL_CASES)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    cases = [tuple(map(int, n.split(":"))) for n in args.cases]
    if (any(len(v) != 3 or min(v) <= 0 or v[1] < 2 for v in cases)
            or len(set(cases)) != len(cases) or args.repeats < 1 or bool(args.prefill) != bool(args.events)):
        parser.error("Expected distinct positive input:output:concurrency, outputs>=2 and paired --events/--prefill")
    args.out.mkdir(exist_ok=False)
    with urlopen(args.decode + "/v1/models", timeout=15) as response:
        models = json.load(response)["data"]
    ctx = next(x["max_model_len"] for x in models if x["id"] == args.model)
    if max(i + o for i, o, _ in cases) > ctx:
        raise ValueError(f"Requested input + output exceeds advertised context {ctx}")
    ask = {"model": args.model, "prompt": CORPUS, "add_special_tokens": False}
    with post(args.decode + "/tokenize", ask, 30) as response:
        vocabulary = json.load(response)["tokens"]
    if not vocabulary or any(type(t) is not int or t < 0 for t in vocabulary):
        raise ValueError("Invalid fixture tokenizer response")
    question = {"model": args.model, "messages": [{"role": "user", "content":
                "What is 6 times 7? Respond with the number only."}], "max_tokens": 32,
                "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    with post(args.base + "/v1/chat/completions", question, args.timeout) as response:
        semantic = json.load(response)
    save(args.out / "semantic.json", semantic)
    if not re.fullmatch(r"\s*42[.!]?\s*", semantic["choices"][0]["message"].get("content") or ""):
        raise ValueError("Semantic arithmetic acceptance failed")
    tag = uuid.uuid4().hex
    save(args.out / "manifest.json", {"model": args.model, "max_model_len": ctx, "cases": args.cases,
         "repeats": args.repeats, "http_socket_timeout_seconds": args.timeout,
         "public_endpoint": args.base, "decode": args.decode,
         "prefill": args.prefill, "vocabulary_sha256": hashlib.sha256(json.dumps(vocabulary).encode()).hexdigest(),
         "input_generation": "inferlab-pd-v1 with case/phase/round/slot; unique cache salt per request",
         "round_design": "one concurrent warmup wave followed by independently salted measured waves per shape",
         "itl": "only intervals between individually delivered token-bearing SSE chunks"})
    waves = []
    with (args.out / "waves.jsonl").open("x", encoding="utf-8") as raw:
        for name, case in zip(args.cases, cases):
            for n in range(args.repeats + 1):
                phase = "warmup" if n == 0 else "measured"
                wave = benchmark_wave(args, name, case, phase, n, vocabulary, tag)
                raw.write(json.dumps(wave, allow_nan=False) + "\n")
                raw.flush()
                waves.append(wave)
                save(args.out / "summary.json", summarize(waves))
                print(f"{name} {phase} {n} accepted={wave['accepted']} wall={wave['wall_s']:.2f}s", flush=True)
                if not wave["accepted"]:
                    raise RuntimeError("Failed wave saved with engine counters and exact response lengths")


if __name__ == "__main__":
    main()
