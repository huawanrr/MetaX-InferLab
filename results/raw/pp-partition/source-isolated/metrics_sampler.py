"""Sample vLLM gauges and counters alongside the PP benchmark (host time, one per second)."""
import datetime
import json
from pathlib import Path
import re
import sys
import time
from urllib.request import urlopen

folder, destination = map(Path, sys.argv[1:])
keys = {"num_requests_running", "num_requests_waiting", "kv_cache_usage_perc",
        "num_preemptions_total", "request_prompt_tokens_count", "request_prompt_tokens_sum",
        "generation_tokens_total", "request_generation_tokens_sum", "request_generation_tokens_count",
        "prompt_tokens_by_source_total", "request_success_total"}
with destination.open("x", encoding="utf-8", buffering=1) as output:
    for _ in range(900):
        tick = time.monotonic()
        summary = folder / "bursts/summary.json"
        try:
            finished = len(json.loads(summary.read_text())) if summary.exists() else 0
            with urlopen("http://127.0.0.1:18411/metrics", timeout=2) as response:
                metrics = response.read().decode()
        except (OSError, ValueError):
            if (folder / "completed.utc").exists():
                break
            time.sleep(1)
            continue
        values = {}
        for metric, labels, value in re.findall(r"^vllm:([a-z_]+)\{([^{}]*)\} ([\d.eE+-]+)$", metrics, re.M):
            if metric not in keys:
                continue
            label = re.search(r'(?:source|finished_reason)="([^"]+)"', labels)
            key = metric + ("/" + label[1] if label else "")
            values[key] = values.get(key, 0) + float(value)
        if "num_preemptions_total" not in values:
            raise ValueError("missing preemption counter")
        output.write(json.dumps({"utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds"),
                                 "finished_waves_at_poll_start": finished, "values": values}) + "\n")
        if (folder / "completed.utc").exists():
            break
        time.sleep(max(0, tick + 1 - time.monotonic()))
