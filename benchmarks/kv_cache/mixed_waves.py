"""Time the first and three warmed four-request waves using the archived input IDs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import queue
import re
import shutil
import subprocess
import threading
import time
from types import SimpleNamespace

from client import json_file, stream_request, write_record


def utc():
    return datetime.now(timezone.utc).isoformat()


def gpu_snapshot():
    text = subprocess.run(["mx-smi"], capture_output=True, text=True, check=True).stdout
    cards = re.findall(r"\|\s*(\d+)\s+MetaX C500[^\n]*?\s(\d+)%\s+Disabled\s*\|\s*\n"
                       r"\|[^\n]*?\b(\d+)/(\d+) MiB", text)
    if len(cards) != 4:
        raise ValueError("Could not read all four cards from mx-smi")
    return {"utc": utc(), "cards": [{"gpu": int(gpu), "util_pct": int(pct),
            "used_mib": int(used), "total_mib": int(total)} for gpu, pct, used, total in cards]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    options = SimpleNamespace(model=args.model, seed=1416, timeout=180, output_tokens=24)
    prompts = json.loads(args.prompt_file.read_bytes())
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.prompt_file, output / "prompt_ids.json")
    report = {"prompt_sha256": hashlib.sha256(args.prompt_file.read_bytes()).hexdigest(),
              "model": args.model, "fixture_order": [0, 0, 1, 2], "waves": []}
    with (output / "requests.jsonl").open("x", encoding="utf-8") as raw, ThreadPoolExecutor(4) as pool:
        for wave, index in enumerate(report["fixture_order"]):
            names = [f"mixed-{index}-{i}" for i in range(4)]
            if [len(prompts[k]) for k in names] != [1536, 128, 1536, 128]:
                raise ValueError("Unexpected input shape")
            before = gpu_snapshot()
            gate = threading.Event()
            ready = queue.Queue()

            def request(key):
                ready.put(key)
                gate.wait()
                return {"wave": wave, "prompt": key, "inputs": len(prompts[key]),
                        **stream_request(args.endpoint, options, prompts[key], None)}

            jobs = [pool.submit(request, key) for key in names]
            for _ in names:
                ready.get(timeout=10)
            started = utc()
            begin = time.perf_counter()
            gate.set()
            rows = [job.result() for job in jobs]
            wall = time.perf_counter() - begin
            ended = utc()
            after = gpu_snapshot()
            for row in rows:
                write_record(raw, row)
            if not all(row["ok"] and row["usage"]["completion_tokens"] == 24 for row in rows):
                raise ValueError("Incomplete stream; see requests.jsonl")
            tokens = sum(row["usage"]["completion_tokens"] for row in rows)
            report["waves"].append({"wave": wave, "phase": "warmup" if wave == 0 else "measured",
                                    "prompt_names": names, "start_utc": started, "end_utc": ended,
                                    "wall_s": wall, "output_tokens": tokens, "output_tokens_per_s": tokens / wall,
                                    "gpu_before": before, "gpu_after": after})
            json_file(output / "summary.json", report)
    measured = report["waves"][1:]
    seconds = sum(row["wall_s"] for row in measured)
    tokens = sum(row["output_tokens"] for row in measured)
    report["warmed"] = {"waves": len(measured), "requests": 12, "output_tokens": tokens,
                        "sum_wave_wall_s": seconds, "output_tokens_per_s": tokens / seconds}
    json_file(output / "summary.json", report)


if __name__ == "__main__":
    main()
