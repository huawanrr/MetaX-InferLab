"""Compare three client-side routing rules on two already-running vLLM replicas.

From the repository root:
  python3 benchmarks/serving/scheduler_probe.py --endpoints http://127.0.0.1:8040 http://127.0.0.1:8050 \
    --model gemma-4-E2B-it --output-dir results/reruns/scheduler/run01

The two base URLs must serve the same model and runtime configuration. Work is
estimated as input IDs plus the common output budget, charged until completion.
The workload is closed-loop: the next request starts when a client slot opens.
"""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
import math
from pathlib import Path
import random
import statistics
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import uuid


POLICIES = ("round_robin", "least_requests", "least_tokens")
CORPUS = (
    "An engineer records the time and temperature during a long train journey. "
    "Each passenger chooses one of several different routes through the city. "
    "Short and long messages arrive at a server throughout the morning. "
    "Compare the distances between the stations shown on the map. "
)


def post(url, payload, timeout):
    request = Request(url, data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    try:
        return urlopen(request, timeout=timeout)
    except HTTPError as error:
        with error:
            detail = error.read(2000).decode(errors="replace")
        raise RuntimeError(f"HTTP {error.code} at {url}: {detail}") from error


def make_prompts(args):
    vocabularies = []
    for base in args.endpoints:
        payload = {"model": args.model, "prompt": CORPUS, "add_special_tokens": False}
        with post(base + "/tokenize", payload, args.timeout) as response:
            vocabularies.append(json.load(response)["tokens"])
    if not vocabularies[0] or vocabularies[0] != vocabularies[1]:
        raise ValueError("Replicas returned empty or different token IDs for the same text")
    rng = random.Random(args.seed)
    lengths = list(args.input_lengths)
    rng.shuffle(lengths)
    return [rng.choices(vocabularies[0], k=length) for length in lengths]


def stream_request(base, args, prompt, salt):
    payload = {"model": args.model, "prompt": prompt, "max_tokens": args.output_tokens,
               "temperature": 0, "seed": args.seed, "ignore_eos": True,
               "add_special_tokens": False, "cache_salt": salt, "stream": True,
               "return_token_ids": True, "stream_options": {"include_usage": True}}
    started = time.perf_counter()
    arrivals = []
    usage = {}
    done = False
    try:
        with post(base + "/v1/completions", payload, args.timeout) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                received_ms = (time.perf_counter() - started) * 1000
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if "error" in event:
                    raise RuntimeError(str(event["error"]))
                if event.get("usage"):
                    usage = event["usage"]
                for choice in event.get("choices", []):
                    token_ids = choice.get("token_ids")
                    if token_ids:
                        arrivals.append((received_ms, len(token_ids)))
        count = sum(size for _, size in arrivals)
        if (not done or count != args.output_tokens or
                usage.get("completion_tokens") != count or usage.get("prompt_tokens") != len(prompt)):
            raise ValueError(f"Invalid token counts or incomplete stream: done={done}, streamed={count}, usage={usage}")
        first, last = arrivals[0][0], arrivals[-1][0]
        single_token_chunks = all(size == 1 for _, size in arrivals)
        # Coalesced chunks have no observable per-token arrival times inside them.
        itl = ([b[0] - a[0] for a, b in zip(arrivals, arrivals[1:])]
               if single_token_chunks else None)
        return {"ok": True, "ttft_ms": first, "tpot_ms": (last - first) / (count - 1),
                "itl_ms": itl, "e2el_ms": (time.perf_counter() - started) * 1000,
                "usage": usage, "chunks_ms_and_tokens": arrivals}
    except Exception as error:
        return {"ok": False, "error": f"{type(error).__name__}: {error}",
                "e2el_ms": (time.perf_counter() - started) * 1000,
                "usage": usage, "chunks_ms_and_tokens": arrivals}


def percentiles(values):
    if not values:
        return {f"p{p}": None for p in (50, 95, 99)}
    ordered = sorted(values)
    result = {}
    for p in (50, 95, 99):
        index = (len(ordered) - 1) * p / 100
        floor = math.floor(index)
        result[f"p{p}"] = ordered[floor] + (index - floor) * (ordered[math.ceil(index)] - ordered[floor])
    return result


def write_record(output, record):
    output.write(json.dumps(record) + "\n")
    output.flush()


def run_round(args, prompts, policy, repeat, salt_prefix, raw):
    records = []
    pending = {}
    counts = [0, 0]
    work = [0, 0]
    next_index = 0
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        while next_index < len(prompts) or pending:
            while next_index < len(prompts) and len(pending) < args.concurrency:
                prompt = prompts[next_index]
                preferred = (next_index + repeat - 1) % 2
                endpoint = preferred
                if policy != "round_robin":
                    load = counts if policy == "least_requests" else work
                    endpoint = min((preferred, 1 - preferred), key=load.__getitem__)
                budget = len(prompt) + args.output_tokens
                record = {"policy": policy, "repeat": repeat, "index": next_index, "endpoint": endpoint,
                          "input_tokens": len(prompt), "output_budget": args.output_tokens,
                          "counts_before": counts.copy(), "work_before": work.copy(),
                          "dispatch_offset_ms": (time.perf_counter() - started) * 1000}
                salt = f"{salt_prefix}-{policy}-{repeat}-{next_index}"
                future = pool.submit(stream_request, args.endpoints[endpoint], args, prompt, salt)
                pending[future] = (record, endpoint, budget)
                counts[endpoint] += 1
                work[endpoint] += budget
                next_index += 1
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                record, endpoint, budget = pending.pop(future)
                counts[endpoint] -= 1
                work[endpoint] -= budget
                record.update(future.result())
                records.append(record)
                write_record(raw, record)
    duration = time.perf_counter() - started
    successful = [r for r in records if r["ok"]]
    complete = len(successful) == len(prompts)
    batched = sum(r["itl_ms"] is None for r in successful)
    stats = {}
    if complete:
        for metric in ("ttft_ms", "tpot_ms", "e2el_ms"):
            stats[metric] = percentiles([r[metric] for r in successful])
        stats["itl_ms"] = percentiles([] if batched else [v for r in successful for v in r["itl_ms"]])
        stats["output_tokens_per_s"] = sum(r["usage"]["completion_tokens"] for r in successful) / duration
    return {"policy": policy, "repeat": repeat, "completed": len(successful),
            "failed": len(prompts) - len(successful), "duration_s": duration,
            "requests_per_endpoint": [sum(r["endpoint"] == i for r in records) for i in (0, 1)],
            "requests_with_coalesced_tokens": batched, "metrics": stats}


def median_metrics(rounds):
    if len(rounds) != 3 or any(r["failed"] for r in rounds):
        return None
    samples = [r["metrics"] for r in rounds]
    medians = {"output_tokens_per_s": statistics.median(s["output_tokens_per_s"] for s in samples)}
    for name in ("ttft_ms", "tpot_ms", "itl_ms", "e2el_ms"):
        medians[name] = {}
        for p in ("p50", "p95", "p99"):
            values = [s[name][p] for s in samples]
            medians[name][p] = statistics.median(values) if None not in values else None
    return medians


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--endpoints", required=True, nargs=2, metavar=("BASE_URL_0", "BASE_URL_1"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument("--timeout", type=int, default=120, help="HTTP socket timeout in seconds")
    parser.add_argument("--input-lengths", type=int, nargs="+", default=[128, 256, 512, 1536] * 3,
                        help="One length per request, shuffled once with --seed and reused for every round")
    args = parser.parse_args()
    args.endpoints = [base.rstrip("/") for base in args.endpoints]
    if (len(set(args.endpoints)) != 2 or not 1 <= args.concurrency <= len(args.input_lengths)
            or len(args.input_lengths) < 2 or min(args.input_lengths) < 1
            or args.output_tokens < 2 or args.timeout < 1):
        parser.error("Need two different base URLs, positive lengths/timeout, a valid concurrency and at least two output tokens")
    prompts = make_prompts(args)
    salt = uuid.uuid4().hex
    directory = args.output_dir
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {**vars(args), "output_dir": str(directory), "prompts": prompts, "salt_prefix": salt,
                "policy_order": [POLICIES[i:] + POLICIES[:i] for i in range(3)],
                "token_work": "input_tokens + max_tokens charged until request completion",
                "itl": "client token arrival gaps, omitted for rounds with a multi-token chunk",
                "tpot": "(last token chunk arrival - first token chunk arrival) / (output tokens - 1)"}
    with (directory / "manifest.json").open("x", encoding="utf-8") as dest:
        json.dump(manifest, dest, indent=2)
    rounds = []
    with (directory / "requests.jsonl").open("x", encoding="utf-8") as raw:
        for endpoint, base in enumerate(args.endpoints):
            result = stream_request(base, args, max(prompts, key=len), f"{salt}-warmup-{endpoint}")
            write_record(raw, {"warmup": True, "endpoint": endpoint, **result})
            if not result["ok"]:
                raise SystemExit(f"Warmup failed on {base}: {result['error']}")
        for repeat, order in enumerate(manifest["policy_order"], 1):
            for policy in order:
                result = run_round(args, prompts, policy, repeat, salt, raw)
                rounds.append(result)
                print(f"{repeat}/3 {policy}: {result['completed']} completed, {result['failed']} failed", flush=True)
    summary = {"rounds": rounds,
               "median_of_three_rounds": {p: median_metrics([r for r in rounds if r["policy"] == p]) for p in POLICIES}}
    with (directory / "summary.json").open("x", encoding="utf-8") as dest:
        json.dump(summary, dest, indent=2)
    return int(any(r["failed"] for r in rounds))


if __name__ == "__main__":
    raise SystemExit(main())
