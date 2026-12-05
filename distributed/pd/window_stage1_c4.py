import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import threading
import time
from uuid import uuid4

from sweep import CORPUS, post, read_events, save
from window_stage1_service import (
    ENDPOINTS, IDLE, PROMPT_COUNTERS, ZERO_COUNTERS, fixture, get_json, metric_deltas,
    metrics, require, rpc, semantic, stream, token_sha,
)


CONCURRENCY = 4
INPUT = 8192
OUTPUT = 128
ROUND_NAMES = ("warmup-0", "measured-1", "measured-2", "measured-3")
TRACE_NAME = "observed-8192-128-c4"


def performance_prompts(vocabulary, phase, repeat):
    return [fixture(vocabulary, INPUT, OUTPUT, phase, repeat)] + [
        random.Random(f"inferlab-pd-v1/{INPUT}:{OUTPUT}:{CONCURRENCY}/{phase}/{repeat}/{slot}").choices(
            vocabulary, k=INPUT)
        for slot in range(1, CONCURRENCY)
    ]


def natural_inputs(path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "kernels" / "attention_prefill"))
    from long_quality import validate_samples

    raw = path.read_bytes()
    samples = json.loads(raw)
    validate_samples(samples)
    documents = samples["documents"]
    return [doc["input_ids"] for doc in documents], {
        "file_sha256": hashlib.sha256(raw).hexdigest(), "source": samples["source"], "revision": samples["revision"],
        "samples": [{"slot": slot, **{key: value for key, value in doc.items() if key != "input_ids"}}
                    for slot, doc in enumerate(documents)],
    }


def transfer_hash(response):
    request_id, = response["request_ids"]
    require(bool(re.fullmatch(r"cmpl-[a-f0-9-]{36}", request_id)), "Unexpected proxy completion ID")
    return hashlib.sha256(f"xfer-{request_id[5:]}".encode()).hexdigest()


def associate_events(events, requests, wave_start, wave_end):
    links = {key: {0: [], 1: []} for key in requests}
    seen = set()
    for index, event in enumerate(events):
        require(event["kind"] == "transfer" and event["role"] == "kv_producer" and event["rank"] in (0, 1)
                and wave_start <= event["clock_ns"] <= wave_end and event["bytes"] > 0
                and event["descriptors"] > 0 and event["duration_s"] > 0, "Invalid or failed producer event")
        keys = event["request_hashes"]
        event_key = event["rank"], event["clock_ns"], tuple(keys)
        require(keys and len(set(keys)) == len(keys) and set(keys) <= requests.keys() and event_key not in seen,
                "Duplicate producer event or unexpected transfer ID")
        seen.add(event_key)
        for key in keys:
            links[key][event["rank"]].append(index)

    result = {}
    for key, response in requests.items():
        indices = links[key]
        require(all(indices.values()), "Each proxy completion must have both producer ranks")
        rank_end = [max(events[i]["clock_ns"] for i in indices[rank]) for rank in (0, 1)]
        handoff = max(rank_end)
        first_token = response["chunk_arrivals"][0][0]
        require(response["start_ns"] <= min(rank_end) <= handoff <= first_token,
                "Producer write is outside the linked request's HTTP-to-first-token interval")
        result[key] = {"rank_event_indices": [indices[0], indices[1]], "rank_last_success_ns": rank_end,
                       "handoff_ns": handoff}
        flat = indices[0] + indices[1]
        if all(len(events[i]["request_hashes"]) == 1 for i in flat):
            result[key]["unshared_bytes_by_rank"] = [sum(events[i]["bytes"] for i in indices[rank])
                                                     for rank in (0, 1)]
    return result


def audit_wave(row):
    requests = row["requests"]
    start, end = row["wave_start_ns"], row["wave_end_ns"]
    require([item["slot"] for item in requests] == list(range(CONCURRENCY)), "Missing or out-of-order request slots")
    require(len({r["prompt_sha256"] for r in requests}) == CONCURRENCY, "Prompts in one wave must be distinct")
    natural = row["name"] == "natural"
    inputs, outputs, seed = (4096, 64, 1751) if natural else (INPUT, OUTPUT, 678)
    identities = {}
    for item in requests:
        response, payload = item["response"], item["payload_without_prompt"]
        require("error" not in response and response["done"] and response["finishes"] == [["length", None]]
                and payload["max_tokens"] == outputs and payload["seed"] == seed and payload["temperature"] == 0
                and payload["ignore_eos"] is True and payload["add_special_tokens"] is False
                and (response["usage"]["prompt_tokens"], response["usage"]["completion_tokens"],
                     response["usage"]["total_tokens"]) == (inputs, outputs, inputs + outputs),
                f"Invalid completion in slot {item['slot']}: {response.get('error', 'usage or finish')}")
        if response.get("redacted_natural_tokens") is True:
            require(natural and "prompt_echo_ids" not in response and "output_token_ids" not in response
                    and response["prompt_echo_count"] == inputs and response["output_count"] == outputs,
                    "Only natural token IDs may be redacted")
            prompt_sha, output_sha = response["prompt_echo_sha256"], response["output_sha256"]
        else:
            require(len(response["prompt_echo_ids"]) == inputs and len(response["output_token_ids"]) == outputs,
                    "Capture lacks full request token IDs")
            prompt_sha = token_sha(response["prompt_echo_ids"])
            output_sha = token_sha(response["output_token_ids"])
        require(prompt_sha == item["prompt_sha256"] and output_sha == item["output_sha256"], "Token hashes disagree")
        chunks = response["chunk_arrivals"]
        times = [t for t, n in chunks]
        require(times and times == sorted(times) and start <= response["start_ns"] <= times[0] <= times[-1]
                <= response["end_ns"] <= end and sum(n for t, n in chunks) == outputs,
                "Invalid token arrival timeline")
        key = transfer_hash(response)
        require(key not in identities, "Duplicate proxy completion ID")
        identities[key] = response

    total = CONCURRENCY * inputs
    deltas = metric_deltas(row["before"], row["after"])
    require(tuple(deltas["prefill"][k] for k in PROMPT_COUNTERS) == (total, 0, 0)
            and tuple(deltas["decode"][k] for k in PROMPT_COUNTERS) == (0, 0, total)
            and all(deltas[role][k] == 0 for role in deltas for k in ZERO_COUNTERS)
            and all(row[snap][role]["values"][k] == 0 for snap in ("before", "after") for role in deltas for k in IDLE),
            "Prompt-source, idle, failure or preemption counters do not describe one full wave")
    events = row["connector_events"]
    links = associate_events(events, identities, start, end)
    result = []
    for item in requests:
        response = item["response"]
        key = transfer_hash(response)
        chunks = response["chunk_arrivals"]
        first, last = chunks[0][0], chunks[-1][0]
        result.append({"slot": item["slot"], "transfer_sha256": key, **links[key],
                       "start_ns": response["start_ns"], "first_ns": first, "end_ns": response["end_ns"],
                       "ttft_ms": (first - response["start_ns"]) / 1e6,
                       "e2e_ms": (response["end_ns"] - response["start_ns"]) / 1e6,
                       "tpot_ms": (last - first) / 1e6 / (outputs - 1),
                       "itl_ms": [(b[0] - a[0]) / 1e6 for a, b in zip(chunks, chunks[1:])]
                       if all(n == 1 for _, n in chunks) else None})
    require(max(item["start_ns"] for item in result) < min(item["end_ns"] for item in result), "Requests did not overlap")
    return {"prompt_source_deltas": deltas, "requests": result,
            "decode_prompt_source_per_slot": {"external_kv_transfer": inputs, "local_compute": 0, "local_cache_hit": 0},
            "handoff_order": sorted([[r["handoff_ns"], r["slot"]] for r in result]),
            "first_token_order": sorted([[r["first_ns"], r["slot"]] for r in result]),
            "response_end_order": sorted([[r["end_ns"], r["slot"]] for r in result]),
            "bytes_by_rank": [sum(e["bytes"] for e in events if e["rank"] == rank) for rank in (0, 1)],
            "descriptors_by_rank": [sum(e["descriptors"] for e in events if e["rank"] == rank) for rank in (0, 1)],
            "event_count": len(events), "shared_transfer_events": sum(len(e["request_hashes"]) > 1 for e in events),
            "wave_ms": (end - start) / 1e6,
            "launch_span_ms": (max(r["start_ns"] for r in result) - start) / 1e6,
            "max_ttft_ms": max(r["ttft_ms"] for r in result),
            "last_first_token_ms": (max(r["first_ns"] for r in result) - start) / 1e6,
            "last_handoff_ms": (max(r["handoff_ns"] for r in result) - start) / 1e6,
            "output_tokens_per_s": CONCURRENCY * outputs * 1e9 / (end - start)}


def wave(run, name, model, prompts, outputs, timeout, seed=678):
    before = metrics()
    require(all(r["values"][key] == 0 for r in before.values() for key in IDLE), "Servers must be idle at each wave")
    release = []
    barrier = threading.Barrier(CONCURRENCY + 1, action=lambda: release.append(time.monotonic_ns()))

    def issue(slot, ids):
        payload = {"model": model, "prompt": ids, "max_tokens": outputs, "temperature": 0, "seed": seed,
                   "ignore_eos": True, "add_special_tokens": False, "cache_salt": uuid4().hex,
                   "stream": True, "return_token_ids": True, "stream_options": {"include_usage": True}}
        barrier.wait(timeout=15)
        response = stream(payload, timeout)
        return {"slot": slot, "prompt_sha256": token_sha(ids), "output_sha256": token_sha(response["output_token_ids"]),
                "payload_without_prompt": {k: v for k, v in payload.items() if k != "prompt"}, "response": response}

    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        futures = [pool.submit(issue, slot, ids) for slot, ids in enumerate(prompts)]
        barrier.wait(timeout=15)
        responses = [f.result() for f in futures]
    end = max(r["response"]["end_ns"] for r in responses)
    start, = release
    row = {"name": name, "wave_start_ns": start, "wave_end_ns": end, "before": before, "requests": responses}
    target = run / f"{name}.json"
    save(target, row)
    expected = sum(map(len, prompts))
    deadline = time.monotonic() + 15
    while True:
        after = metrics()
        deltas = metric_deltas(before, after)
        stable = all(sum(r[k] for k in PROMPT_COUNTERS) >= expected for r in deltas.values())
        idle = all(r["values"][k] == 0 for r in after.values() for k in IDLE)
        if (stable and idle) or any("error" in r["response"] for r in responses) or time.monotonic() >= deadline:
            break
        time.sleep(0.2)
    row.update(after=after, connector_events=read_events(run / "connector-events", start, end))
    save(target, row)
    derived = audit_wave(row)
    row["analysis"] = derived
    save(target, row)
    print(f"{name} accepted: max TTFT {derived['max_ttft_ms']:.3f} ms, "
          f"wave {derived['wave_ms']:.3f} ms, last handoff {derived['last_handoff_ms']:.3f} ms", flush=True)


def trace(run, args, vocabulary):
    tag = "pdc4-" + uuid4().hex
    rpc(run, "status")
    rpc(run, "begin", tag)
    try:
        wave(run, TRACE_NAME, args.model, performance_prompts(vocabulary, "diagnostic", 0), OUTPUT, args.timeout)
    finally:
        for item in rpc(run, "end", tag):
            rank = item["rank"]
            source = run / "worker-evidence" / "kv_producer" / "quality-trace" / tag / f"rank-{rank}.jsonl"
            require(Path(item["path"]).resolve() == source.resolve(), "Unexpected trace path")
            (run / f"trace-rank-{rank}.jsonl.gz").write_bytes(gzip.compress(source.read_bytes(), mtime=0))


def main():
    parser = argparse.ArgumentParser(description="Capture four synchronized Gemma 4 requests through Mooncake")
    parser.add_argument("run", type=Path)
    parser.add_argument("arm", choices=("baseline", "stage1"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--natural-samples", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=240)
    args = parser.parse_args()
    natural_prompts, source = natural_inputs(args.natural_samples)
    save(args.run / "natural-input.json", source)
    with post(ENDPOINTS["decode"] + "/tokenize", {"model": args.model, "prompt": CORPUS,
              "add_special_tokens": False}, args.timeout) as response:
        vocabulary = json.load(response)["tokens"]
    require(vocabulary and all(type(t) is int and t >= 0 for t in vocabulary), "Invalid fixture tokens")
    models = {role: get_json(url, "/v1/models")["data"] for role, url in ENDPOINTS.items()}
    require(all(len(rows) == 1 and rows[0]["id"] == args.model and rows[0]["max_model_len"] == 33280
                for rows in models.values()), "Unexpected model or context budget")
    save(args.run / "workload.json", {"arm": args.arm, "model": args.model, "models": models,
         "vocabulary": vocabulary, "inputs": INPUT, "outputs": OUTPUT, "concurrency": CONCURRENCY,
         "slot0": "same C1 fixture for performance phase/repeat", "subsequent_slots": "inferlab-pd-v1/8192:128:4/{phase}/{repeat}/{slot}",
         "measurement": "one synchronized warmup, three synchronized formal waves, independent salts"})
    for name in ROUND_NAMES:
        phase, repeat = name.split("-")
        wave(args.run, name, args.model, performance_prompts(vocabulary, phase, int(repeat)), OUTPUT, args.timeout)
    semantic(args.run, args)
    wave(args.run, "natural", args.model, natural_prompts, 64, args.timeout, seed=1751)
    trace(args.run, args, vocabulary)


if __name__ == "__main__":
    main()
