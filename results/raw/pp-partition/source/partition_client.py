"""Measure fixed-length concurrent bursts against an already ready PP service."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import statistics
import time
from types import SimpleNamespace
import uuid

from scheduler_probe import CORPUS, percentiles, post, stream_request, write_record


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
                        start = time.perf_counter()
                        jobs = [pool.submit(stream_request, args.endpoint, options, prompts[inputs][i],
                                            f"{unique}-{inputs}-{concurrency}-{repeat}-{i}")
                                for i in range(concurrency)]
                        rows = [job.result() for job in jobs]
                        duration = time.perf_counter() - start
                        for index, row in enumerate(rows):
                            write_record(raw, {"inputs": inputs, "concurrency": concurrency,
                                               "repeat": repeat, "index": index, **row})
                        if not all(row["ok"] for row in rows):
                            raise RuntimeError("Incomplete response. See requests.jsonl")
                        coalesced = sum(row["itl_ms"] is None for row in rows)
                        intervals = [] if coalesced else [v for row in rows for v in row["itl_ms"]]
                        wave = {"inputs": inputs, "concurrency": concurrency, "repeat": repeat,
                                "phase": "warmup" if repeat == 0 else "measured",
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
