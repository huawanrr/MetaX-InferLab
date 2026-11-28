"""Paired streaming workload for prefix caching, chunked prefill, and eager execution."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
import sys
import time
from urllib.request import urlopen

serving_tools = Path(__file__).resolve().parents[1] / "serving"
if (serving_tools / "scheduler_probe.py").is_file():
    sys.path.insert(0, str(serving_tools))
from scheduler_probe import post, stream_request, write_record


def json_file(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def snapshot(base, path):
    with urlopen(base + "/metrics", timeout=20) as response:
        lines = response.read().decode().splitlines()
    selected = [line for line in lines if line.startswith(
        ("vllm:cache_config_info{", "vllm:prefix_cache_hits_total{", "vllm:prefix_cache_queries_total{")
    )]
    path.write_text("\n".join(selected) + "\n", encoding="utf-8")
    return {
        metric: sum(float(line.rsplit(" ", 1)[1]) for line in selected if line.startswith(f"vllm:prefix_cache_{metric}_total{{"))
        for metric in ("hits", "queries")
    }


def percentile50(rows, field):
    return statistics.median(row[field] for row in rows) if rows else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.seed, args.timeout, args.output_tokens = 1416, 180, 24
    args.output.mkdir(parents=True, exist_ok=False)
    rng = random.Random(args.seed)
    # These IDs are within both pinned Gemma vocabularies and outside special-token IDs.
    prompts = {key: [rng.randrange(1024, 16000) for _ in range(length)] for key, length in
               [("shared", 1536)] + [(f"cold-{i}", 1536) for i in range(3)]}
    for repeat in range(3):
        for i, length in enumerate((1536, 128, 1536, 128)):
            prompts[f"mixed-{repeat}-{i}"] = [rng.randrange(1024, 16000) for _ in range(length)]
    json_file(args.output / "prompt_ids.json", prompts)
    digest = hashlib.sha256((args.output / "prompt_ids.json").read_bytes()).hexdigest()
    # Check text generation before feeding synthetic token sequences.
    payload = {"model": args.model, "messages": [{"role": "user", "content": "What is 6 times 7? Answer with the number."}],
               "temperature": 0, "max_tokens": 64, "chat_template_kwargs": {"enable_thinking": False}}
    with post(args.base + "/v1/chat/completions", payload, args.timeout) as response:
        semantic = json.load(response)
    json_file(args.output / "semantic.json", semantic)
    if not re.search(r"\b42\b", semantic["choices"][0]["message"].get("content") or ""):
        raise ValueError("known-answer check failed")

    rows = []
    summary = {"model": args.model, "seed": args.seed, "prompt_file_sha256": digest,
               "output_tokens": args.output_tokens, "cases": {}}

    def request(key):
        return {"prompt": key, "inputs": len(prompts[key]), **stream_request(args.base, args, prompts[key], None)}

    def save_batch(case, batch, raw):
        for row in batch:
            row["case"] = case
            rows.append(row)
            write_record(raw, row)
        if not all(row["ok"] for row in batch):
            raise ValueError(f"incomplete {case} stream, see requests.jsonl")

    with (args.output / "requests.jsonl").open("x", encoding="utf-8") as raw:
        save_batch("warmup", [request("shared")], raw)
        for case in ("repeated_prefix", "unique_prefix", "mixed"):
            before = snapshot(args.base, args.output / f"{case}-before.prom")
            start = time.perf_counter()
            for repeat in range(3):
                if case == "mixed":
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        batch = list(pool.map(request, [f"mixed-{repeat}-{i}" for i in range(4)]))
                else:
                    key = "shared" if case == "repeated_prefix" else f"cold-{repeat}"
                    batch = [request(key)]
                save_batch(case, batch, raw)
            duration = time.perf_counter() - start
            after = snapshot(args.base, args.output / f"{case}-after.prom")
            records = [row for row in rows if row["case"] == case]
            deltas = {key: after[key] - before[key] for key in before}
            summary["cases"][case] = {
                "successful_requests": len(records), "elapsed_s": duration,
                "output_tokens_per_second": len(records) * args.output_tokens / duration,
                "ttft_p50_ms": percentile50(records, "ttft_ms"), "tpot_p50_ms": percentile50(records, "tpot_ms"),
                "by_input_length": {
                    str(length): {key: percentile50([r for r in records if r["inputs"] == length], key)
                                  for key in ("ttft_ms", "tpot_ms")} for length in sorted({r["inputs"] for r in records})
                },
                "prefix_counter_delta": deltas,
                "prefix_hit_ratio": deltas["hits"] / deltas["queries"] if deltas["queries"] else None,
            }
            json_file(args.output / "summary.json", summary)


if __name__ == "__main__":
    main()
