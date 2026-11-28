"""Measure sequential vLLM streaming completions at known token lengths.

The default cases require --max-model-len 16896 or higher. Each shape gets
one independently salted warmup and three independently salted measurements.
To compare small models, pass --cases 512:128 on each matching deployment.
"""

import argparse
import json
from pathlib import Path
import random
import statistics
from types import SimpleNamespace
from urllib.request import urlopen
import uuid

from scheduler_probe import CORPUS, post, stream_request, write_record


def parse_case(value):
    try:
        inputs, outputs = map(int, value.split(":"))
        if inputs > 0 and outputs >= 2:
            return inputs, outputs
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Expected input:output with input > 0 and output >= 2")


def save_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def summarize(records, cases):
    summary = {}
    for inputs, outputs in cases:
        name = f"{inputs}:{outputs}"
        rows = [r for r in records if r["case"] == name]
        warmup = next((r for r in rows if r["phase"] == "warmup"), None)
        measured = [r for r in rows if r["phase"] == "measured"]
        successes = [r for r in measured if r["ok"]]
        item = {"warmup_ok": warmup["ok"] if warmup else None, "attempted": len(measured),
                "succeeded": len(successes), "errors": [r["error"] for r in rows if not r["ok"]]}
        if len(successes) == 3:
            for key in ("ttft_ms", "tpot_ms", "e2el_ms", "output_tokens_per_s", "decode_tokens_per_s"):
                values = [r[key] for r in successes]
                item[key] = ({"min": min(values), "median": statistics.median(values), "max": max(values)}
                             if all(v is not None for v in values) else None)
        summary[name] = item
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True, help="Base URL, e.g. http://127.0.0.1:8000")
    parser.add_argument("--model", required=True, help="Served model name")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", type=parse_case, default=[(8192, 256), (16384, 512)])
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--timeout", type=int, default=300, help="HTTP socket timeout in seconds")
    args = parser.parse_args()
    if len(set(args.cases)) != len(args.cases) or args.timeout < 1:
        parser.error("Each input:output case must be unique and timeout must be positive")
    base = args.endpoint.rstrip("/")
    directory = args.output_dir
    directory.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex
    plan = {"endpoint": base, "model": args.model, "cases": args.cases, "concurrency": 1,
            "seed": args.seed, "run_id": run_id, "required_max_model_len": max(i + o for i, o in args.cases),
            "repetitions": 3, "warmups_per_case": 1, "cache_salt": "unique per request, including warmups",
            "output_tokens_per_s": "all generated tokens divided by client end-to-end seconds",
            "decode_tokens_per_s": "1000 / TPOT in milliseconds, using first and last token-bearing chunk"}
    with (directory / "manifest.json").open("x", encoding="utf-8") as output:
        json.dump(plan, output, indent=2)
    try:
        with urlopen(base + "/v1/models", timeout=args.timeout) as response:
            plan["advertised_models"] = [{"id": item.get("id"), "max_model_len": item.get("max_model_len")}
                                         for item in json.load(response)["data"]]
    except Exception as error:
        plan["model_list_error"] = f"{type(error).__name__}: {error}"
    save_json(directory / "manifest.json", plan)
    try:
        with post(base + "/tokenize", {"model": args.model, "prompt": CORPUS,
                                       "add_special_tokens": False}, args.timeout) as response:
            pool = json.load(response)["tokens"]
        if not pool or any(type(t) is not int or t < 0 for t in pool):
            raise ValueError("/tokenize returned empty or invalid token IDs")
        # One random sequence per input length, identical across that shape's repeats.
        prompts = {n: random.Random(f"{args.seed}:{n}").choices(pool, k=n) for n, _ in args.cases}
        save_json(directory / "prompt_ids.json", prompts)
    except Exception as error:
        reason = f"{type(error).__name__}: {error}"
        save_json(directory / "summary.json", {"setup_error": reason, "cases": summarize([], args.cases)})
        print(f"Tokenization failed: {reason}", flush=True)
        return 2

    records = []
    with (directory / "requests.jsonl").open("x", encoding="utf-8") as raw:
        for repeat in range(4):
            phase = "warmup" if repeat == 0 else "measured"
            offset = max(0, repeat - 1) % len(args.cases)
            for inputs, outputs in args.cases[offset:] + args.cases[:offset]:
                name = f"{inputs}:{outputs}"
                salt = f"{run_id}-{inputs}-{outputs}-{repeat}"
                options = SimpleNamespace(model=args.model, timeout=args.timeout, seed=args.seed, output_tokens=outputs)
                record = {"case": name, "phase": phase, "repeat": repeat, "cache_salt": salt,
                          **stream_request(base, options, prompts[inputs], salt)}
                if record["ok"]:
                    record["output_tokens_per_s"] = 1000 * record["usage"]["completion_tokens"] / record["e2el_ms"]
                    record["decode_tokens_per_s"] = 1000 / record["tpot_ms"] if record["tpot_ms"] > 0 else None
                write_record(raw, record)
                records.append(record)
                save_json(directory / "summary.json", {"cases": summarize(records, args.cases)})
                print(f"{name} {phase} {repeat}: {record.get('error', 'ok')}", flush=True)
    return int(any(not r["ok"] for r in records))


if __name__ == "__main__":
    raise SystemExit(main())
