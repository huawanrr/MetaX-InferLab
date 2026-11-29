"""Measure fixed-length concurrent bursts against an already ready PP service."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import statistics
import time
from types import SimpleNamespace
from urllib.request import urlopen
import uuid

from scheduler_probe import CORPUS, percentiles, post, stream_request, write_record


def metrics_snapshot(endpoint):
    prefixes = tuple(f"vllm:{key}{{" for key in (
        "num_preemptions_total", "kv_cache_usage_perc", "num_requests_running", "num_requests_waiting",
        "request_prompt_tokens_count", "request_prompt_tokens_sum", "request_generation_tokens_sum",
        "request_success_total", "prompt_tokens_by_source_total"))
    with urlopen(endpoint + "/metrics", timeout=10) as response:
        lines = [line for line in response.read().decode().splitlines() if line.startswith(prefixes)]
    if not all(any(line.startswith(prefix) for line in lines) for prefix in prefixes):
        raise ValueError("Missing PP scheduler or workload counters")
    return {"utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "lines": lines}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", default="gemma-4-31B-it")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    options = SimpleNamespace(model=args.model, timeout=240, seed=1751, output_tokens=128)
    with post(args.endpoint + "/tokenize", {"model": args.model, "prompt": CORPUS,
                                           "add_special_tokens": False}, 60) as response:
        vocabulary = json.load(response)["tokens"]
    prompts = {n: [random.Random(f"1751:{n}:{i}").choices(vocabulary, k=n)
                   for i in range(4)] for n in (512, 2048)}
    (args.out / "prompts.json").write_text(json.dumps(prompts), encoding="utf-8")
    waves = []
    unique = uuid.uuid4().hex
    with (args.out / "requests.jsonl").open("x", encoding="utf-8") as raw:
        for inputs in (512, 2048):
            for concurrency in (1, 4):
                with ThreadPoolExecutor(concurrency) as pool:
                    for repeat in range(4):
                        before = metrics_snapshot(args.endpoint)
                        start = time.perf_counter()
                        jobs = [pool.submit(stream_request, args.endpoint, options, prompts[inputs][i],
                                            f"{unique}-{inputs}-{concurrency}-{repeat}-{i}")
                                for i in range(concurrency)]
                        rows = [job.result() for job in jobs]
                        duration = time.perf_counter() - start
                        after = metrics_snapshot(args.endpoint)
                        for index, row in enumerate(rows):
                            write_record(raw, {"inputs": inputs, "concurrency": concurrency,
                                               "repeat": repeat, "index": index, **row})
                        if not all(row["ok"] for row in rows):
                            raise RuntimeError("Incomplete response. See requests.jsonl")
                        coalesced = sum(row["itl_ms"] is None for row in rows)
                        intervals = [] if coalesced else [v for row in rows for v in row["itl_ms"]]
                        wave = {"inputs": inputs, "concurrency": concurrency, "repeat": repeat,
                                "phase": "warmup" if repeat == 0 else "measured",
                                "before": before, "after": after,
                                "wall_s": duration, "output_tokens_per_s": 128 * concurrency / duration,
                                "ttft_ms": statistics.median(row["ttft_ms"] for row in rows),
                                "tpot_ms": statistics.median(row["tpot_ms"] for row in rows),
                                "requests_with_coalesced_tokens": coalesced,
                                "itl_intervals": len(intervals), "itl_ms": percentiles(intervals)}
                        waves.append(wave)
                        (args.out / "summary.json").write_text(json.dumps(waves, indent=2) + "\n", encoding="utf-8")
                        print(inputs, concurrency, repeat, round(wave["output_tokens_per_s"], 3), flush=True)


if __name__ == "__main__":
    main()
