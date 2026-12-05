import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
import struct
import sys
import time
from urllib.request import urlopen
from uuid import uuid4

from cancel_probe import sample
from sweep import CORPUS, post, producer_events, read_events, save


PROXY = "http://127.0.0.1:8030"
ENDPOINTS = {"prefill": "http://127.0.0.1:8010", "decode": "http://127.0.0.1:8020"}
SOURCE = "prompt_tokens_by_source_total/"
PROMPT_COUNTERS = tuple(SOURCE + name for name in ("local_compute", "local_cache_hit", "external_kv_transfer"))
ZERO_COUNTERS = ("num_preemptions_total", "request_success_total/error")
IDLE = ("num_requests_running", "num_requests_waiting")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def token_sha(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def get_json(base, route):
    with urlopen(base + route, timeout=20) as response:
        return json.load(response)


def metrics():
    return {role: sample(base, 15) for role, base in ENDPOINTS.items()}


def metric_deltas(before, after):
    return {role: {key: current["values"][key] - before[role]["values"][key]
                   for key in (*PROMPT_COUNTERS, *ZERO_COUNTERS)}
            for role, current in after.items()}


def rpc(run, button, tag=None):
    body = {"method": "inferlab_quality_trace", "kwargs": {"action": button, "tag": tag}, "timeout": 45}
    with post(ENDPOINTS["prefill"] + "/collective_rpc", body, 55) as response:
        rows = sorted(json.load(response)["results"], key=lambda r: r["rank"])
    save(run / f"trace-{button}.json", {"request": body, "workers": rows})
    require([row["rank"] for row in rows] == [0, 1], "Expected both producer rank receipts")
    for row in rows:
        worker = json.loads((run / "worker-evidence" / "kv_producer" / "startup" /
                             f"rank-{row['rank']}.json").read_bytes())
        require(all(worker[k] == row[k] for k in ("pid", "rank", "source_sha256")), "Producer changed")
        require(row["active"] is False if button == "status" else row["action"] == button and row["tag"] == tag,
                "Unexpected Prefill observer state")
    return rows


def stream(payload, timeout):
    started = time.monotonic_ns()
    result = {"start_ns": started, "chunk_arrivals": [], "output_token_ids": [], "finishes": [],
              "prompt_echo_ids": None, "usage": {}, "request_ids": [], "done": False}
    try:
        with post(PROXY + "/v1/completions", payload, timeout) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                arrival = time.monotonic_ns()
                data = line[5:].strip()
                if data == b"[DONE]":
                    result["done"] = True
                    break
                event = json.loads(data)
                if "error" in event:
                    raise RuntimeError(str(event["error"]))
                if event.get("id") and event["id"] not in result["request_ids"]:
                    result["request_ids"].append(event["id"])
                if event.get("usage"):
                    result["usage"] = event["usage"]
                for choice in event.get("choices", []):
                    require(choice["index"] == 0, "Expected one completion choice")
                    if choice.get("prompt_token_ids") is not None:
                        result["prompt_echo_ids"] = choice["prompt_token_ids"]
                    if choice.get("token_ids"):
                        ids = choice["token_ids"]
                        require(all(type(i) is int and 0 <= i < 2**32 for i in ids), "Invalid output IDs")
                        result["output_token_ids"].extend(ids)
                        result["chunk_arrivals"].append([arrival, len(ids)])
                    if choice.get("finish_reason") is not None:
                        result["finishes"].append([choice["finish_reason"], choice.get("stop_reason")])
        require(result["prompt_echo_ids"] == payload["prompt"], "Engine did not echo the exact prompt IDs")
        require(result["done"] and result["finishes"] == [["length", None]]
                and len(result["output_token_ids"]) == payload["max_tokens"]
                and result["usage"].get("prompt_tokens") == len(payload["prompt"])
                and result["usage"].get("completion_tokens") == payload["max_tokens"]
                and result["usage"].get("total_tokens") == len(payload["prompt"]) + payload["max_tokens"]
                and len(result["request_ids"]) == 1, "Unexpected streamed IDs, completion length or finish")
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    finally:
        result["end_ns"] = time.monotonic_ns()
    return result


def wave(run, name, model, ids, outputs, timeout, seed=678):
    payload = {"model": model, "prompt": ids, "max_tokens": outputs, "temperature": 0, "seed": seed,
               "ignore_eos": True, "add_special_tokens": False, "cache_salt": uuid4().hex,
               "stream": True, "return_token_ids": True, "stream_options": {"include_usage": True}}
    before = metrics()
    require(all(r["values"][key] == 0 for r in before.values() for key in IDLE), "Servers must be idle")
    wave_start_ns = time.monotonic_ns()
    response = stream(payload, timeout)
    wave_end_ns = time.monotonic_ns()
    path = run / f"{name}.json"
    row = {"name": name, "prompt_tokens": len(ids), "prompt_sha256": token_sha(ids),
           "payload_without_prompt": {key: v for key, v in payload.items() if key != "prompt"},
           "response": response, "wave_start_ns": wave_start_ns, "wave_end_ns": wave_end_ns, "before": before}
    save(path, row)
    require("error" not in response, str(response.get("error")))
    deadline = time.monotonic() + 15
    while True:
        after = metrics()
        deltas = metric_deltas(before, after)
        if (all(sum(current[key] for key in PROMPT_COUNTERS) >= len(ids) for current in deltas.values())
                and all(r["values"][key] == 0 for r in after.values() for key in IDLE)) or time.monotonic() >= deadline:
            break
        time.sleep(0.2)
    events = read_events(run / "connector-events", wave_start_ns, wave_end_ns)
    transfers = sorted(producer_events(events), key=lambda x: x["rank"])
    row.update(after=after, deltas=deltas, connector_events=events, accepted=False)
    save(path, row)
    require(tuple(deltas["prefill"][k] for k in PROMPT_COUNTERS) == (len(ids), 0, 0)
            and tuple(deltas["decode"][k] for k in PROMPT_COUNTERS) == (0, 0, len(ids))
            and all(current[k] == 0 for current in deltas.values() for k in ZERO_COUNTERS)
            and all(r["values"][key] == 0 for r in after.values() for key in IDLE),
            "Expected one full handoff, zero recompute, cache hits, engine errors and preemptions")
    request_id = response["request_ids"][0]
    require(request_id.startswith("cmpl-"), "Unexpected proxy completion ID")
    transfer_sha = hashlib.sha256(f"xfer-{request_id.removeprefix('cmpl-')}".encode()).hexdigest()
    require(len(events) == len(transfers) == 2 and [event["rank"] for event in transfers] == [0, 1]
            and all(event["bytes"] > 0 and event["duration_s"] > 0 and event["descriptors"] > 0
                    and event["request_hashes"] == [transfer_sha] for event in transfers),
            "Expected two successful positive-byte producer writes for this exact proxy completion")
    starts = response["start_ns"]
    chunks = response["chunk_arrivals"]
    last_tx = max(event["clock_ns"] for event in transfers)
    require(starts <= last_tx <= chunks[0][0], "Producer did not finish before the first output token")
    row.update(accepted=True, output_sha256=token_sha(response["output_token_ids"]),
               ttft_ms=(chunks[0][0] - starts) / 1e6,
               e2e_ms=(response["end_ns"] - starts) / 1e6,
               wave_ms=(wave_end_ns - wave_start_ns) / 1e6,
               tpot_ms=(chunks[-1][0] - chunks[0][0]) / 1e6 / (outputs - 1),
               itl_ms=[(b[0] - a[0]) / 1e6 for a, b in zip(chunks, chunks[1:])]
               if all(size == 1 for _, size in chunks) else None,
               handoff_ms=(last_tx - wave_start_ns) / 1e6,
               after_handoff_to_first_ms=(chunks[0][0] - last_tx) / 1e6)
    save(path, row)
    print(f"{name} accepted TTFT {row['ttft_ms']:.2f}ms  E2E {row['e2e_ms']:.2f}ms", flush=True)


def fixture(vocabulary, inputs, outputs, phase, repeat):
    seed = f"inferlab-pd-v1/{inputs}:{outputs}:1/{phase}/{repeat}/0"
    return random.Random(seed).choices(vocabulary, k=inputs)


def trace(run, args, vocabulary):
    tag = "pd-" + uuid4().hex
    rpc(run, "status")
    rpc(run, "begin", tag)
    try:
        wave(run, "observed-8192-2", args.model, fixture(vocabulary, 8192, 2, "diagnostic", 0), 2, args.timeout)
    finally:
        rows = rpc(run, "end", tag)
        for item in rows:
            aid = item["rank"]
            expected = run / "worker-evidence" / "kv_producer" / "quality-trace" / tag / f"rank-{aid}.jsonl"
            require(Path(item["path"]).resolve() == expected.resolve(), "Unexpected trace path")
            (run / f"trace-rank-{aid}.jsonl.gz").write_bytes(gzip.compress(expected.read_bytes(), mtime=0))


def semantic(run, args):
    body = {"model": args.model, "messages": [{"role": "user", "content":
            "What is 6 times 7? Respond with the number only."}], "max_tokens": 32, "temperature": 0,
            "seed": 678, "cache_salt": uuid4().hex, "chat_template_kwargs": {"enable_thinking": False}}
    with post(PROXY + "/v1/chat/completions", body, args.timeout) as response:
        result = json.load(response)
    save(run / "semantic.json", {"request": body, "response": result})
    answer = result["choices"][0]["message"]["content"]
    require(bool(re.fullmatch(r"\s*42[.!]?\s*", answer or "")), "Arithmetic answer was not 42")


def natural_input(path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "kernels" / "attention_prefill"))
    from long_quality import validate_samples

    data = path.read_bytes()
    samples = json.loads(data)
    validate_samples(samples)
    doc = samples["documents"][0]
    source = {"file_sha256": hashlib.sha256(data).hexdigest(),
              "sample": {key: v for key, v in doc.items() if key != "input_ids"},
              "source": samples["source"], "revision": samples["revision"]}
    return doc["input_ids"], source


def main():
    parser = argparse.ArgumentParser(description="Test one Gemma 4 Mooncake window deployment from the original proxy")
    parser.add_argument("run", type=Path)
    parser.add_argument("arm", choices=("diagnostic", "baseline", "stage1"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--natural-samples", type=Path)
    parser.add_argument("--timeout", type=float, default=240)
    args = parser.parse_args()
    if args.arm != "diagnostic" and args.natural_samples is None:
        parser.error("Provide --natural-samples for a formal arm")
    with post(ENDPOINTS["decode"] + "/tokenize", {"model": args.model, "prompt": CORPUS,
              "add_special_tokens": False}, args.timeout) as reply:
        vocabulary = json.load(reply)["tokens"]
    models = {role: get_json(base, "/v1/models")["data"] for role, base in ENDPOINTS.items()}
    require(all(len(value) == 1 and value[0]["id"] == args.model and value[0]["max_model_len"] == 33280
                for value in models.values()), "Unexpected model or context length")
    save(args.run / "workload.json", {"arm": args.arm, "model": args.model, "models": models,
         "vocabulary": vocabulary, "prompt_rng": "inferlab-pd-v1/{input}:{output}:1/{phase}/{repeat}/0",
         "measurement": "one warmup then three serial formal requests, with independent cache salts"})
    if args.arm != "diagnostic":
        natural_ids, source = natural_input(args.natural_samples)
        save(args.run / "natural-input.json", source)
        for repeat in range(4):
            phase = "measured" if repeat else "warmup"
            wave(args.run, f"{phase}-{repeat}", args.model, fixture(vocabulary, 8192, 128, phase, repeat),
                 128, args.timeout)
        semantic(args.run, args)
        wave(args.run, "natural", args.model, natural_ids, 64, args.timeout, seed=1751)
    trace(args.run, args, vocabulary)


if __name__ == "__main__":
    main()
