"""Summarize repeated vLLM runs with the raw results kept in each run directory."""

import argparse
import json
import re
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path

RUN_ID = re.compile(r"i(\d+)_o(\d+)_c(\d+)_r(\d+)")
SERVER_LOG_FIELDS = {
    "weight_memory_gib": r"Model loading took ([\d.]+) GiB memory",
    "weight_load_s": r"Model loading took [\d.]+ GiB memory and ([\d.]+) seconds",
    "compile_s": r"torch\.compile took ([\d.]+) s",
    "engine_warmup_s": r"Initial profiling/warmup run took ([\d.]+) s",
    "available_kv_gib": r"Available KV cache memory: ([\d.]+) GiB",
    "kv_tokens": r"GPU KV cache size: ([\d,]+) tokens",
    "graph_capture_s": r"Graph capturing finished in ([\d.]+) secs",
}
TIMING_METRICS = tuple(
    f"p{percentile}_{metric}_ms"
    for metric in ("ttft", "tpot", "itl", "e2el")
    for percentile in (50, 95, 99)
)

def sample_sum(path, metric):
    total = 0.0
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.startswith((metric + "{", metric + " ")):
                total += float(line.rsplit(maxsplit=1)[-1])
    return total

def metric_delta(prefix, metric, source=""):
    before = prefix.with_suffix(f"{source}.before.prom")
    after = prefix.with_suffix(f"{source}.after.prom")
    if not before.is_file() or not after.is_file():
        return 0.0
    return sample_sum(after, metric) - sample_sum(before, metric)

def serving_startup(directory):
    start = directory / "start.txt"
    ready = directory / "ready.txt"
    fields = {}
    if start.is_file() and ready.is_file():
        started, readied = (datetime.fromisoformat(path.read_text().strip()) for path in (start, ready))
        fields["start_to_ready_s"] = (readied - started).total_seconds()
    stdout = directory / "stdout.log"
    if stdout.is_file():
        log = stdout.read_text(encoding="utf-8", errors="replace")
        for key, pattern in SERVER_LOG_FIELDS.items():
            matches = re.findall(pattern, log)
            if matches:
                fields[key] = float(matches[-1].replace(",", ""))
    return fields

def gpu_peaks(directory):
    log = directory / "gpu.log"
    peaks = {}
    if log.is_file():
        device = None
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            card = re.search(r"^\|\s*(\d+)\s+MetaX C500\b.*\|\s*(\d+)%\s+\S+\s*\|", line)
            if card:
                device, util = (int(value) for value in card.groups())
                record = peaks.setdefault(device, {"sampled_util_peak_pct": 0, "sampled_memory_peak_mib": 0})
                record["sampled_util_peak_pct"] = max(record["sampled_util_peak_pct"], util)
            memory = re.search(r"\b(\d+)\s*/\s*65536 MiB\b", line)
            if memory and device is not None:
                record = peaks[device]
                record["sampled_memory_peak_mib"] = max(record["sampled_memory_peak_mib"], int(memory[1]))
                device = None
    return peaks

def summarize(directory):
    workloads = defaultdict(list)
    for path in sorted((directory / "bench").glob("*.json")):
        match = RUN_ID.fullmatch(path.stem)
        if not match:
            continue
        input_len, output_len, concurrency, repeat = map(int, match.groups())
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("completed") != 12 or result.get("failed") != 0:
            raise ValueError(f"Incomplete requests in {path}")
        if result["total_input_tokens"] != 12 * input_len or result["total_output_tokens"] != 12 * output_len:
            raise ValueError(f"Unexpected measured token counts in {path}")
        sample = {key: result[key] for key in ("output_throughput", *TIMING_METRICS)}
        sample["repeat"] = repeat
        prefix = path.with_suffix("")
        for stage in ("prefill", "decode"):
            source = ".prefill" if stage == "prefill" and (directory / "prefill").is_dir() else ""
            name = f"vllm:request_{stage}_time_seconds"
            sample[f"{stage}_hist_count"] = int(metric_delta(prefix, name + "_count", source))
            sample[f"{stage}_hist_total_s"] = metric_delta(prefix, name + "_sum", source)
        is_pd = (directory / "prefill").is_dir()
        for counter in ("hits", "queries"):
            metric = f"vllm:prefix_cache_{counter}_total"
            sample[f"prefix_cache_{counter}"] = int(metric_delta(prefix, metric, ".prefill" if is_pd else ""))
            if is_pd:
                sample[f"decode_prefix_cache_{counter}"] = int(metric_delta(prefix, metric))
        workloads[input_len, output_len, concurrency].append(sample)
    groups = []
    for (input_len, output_len, concurrency), samples in sorted(workloads.items()):
        metrics = {key: statistics.median(s[key] for s in samples) for key in ("output_throughput", *TIMING_METRICS)}
        for stage in ("prefill", "decode"):
            count = sum(s[f"{stage}_hist_count"] for s in samples)
            total = sum(s[f"{stage}_hist_total_s"] for s in samples)
            metrics[f"server_{stage}_hist_count_including_warmup"] = count
            metrics[f"server_{stage}_mean_ms_including_warmup"] = 1000 * total / count if count else None
        queries = sum(s["prefix_cache_queries"] for s in samples)
        hits = sum(s["prefix_cache_hits"] for s in samples)
        metrics["prefix_cache_hit_pct_including_warmup"] = 100 * hits / queries if queries else None
        if "decode_prefix_cache_queries" in samples[0]:
            queries = sum(s["decode_prefix_cache_queries"] for s in samples)
            hits = sum(s["decode_prefix_cache_hits"] for s in samples)
            metrics["decode_prefix_cache_hit_pct_including_warmup"] = 100 * hits / queries if queries else None
        groups.append({
            "input_len": input_len,
            "output_len": output_len,
            "concurrency": concurrency,
            "repeats": len(samples),
            "measured_requests": 12 * len(samples),
            "median_of_repeats": metrics,
            "samples": samples,
        })
    startup = {"engine": serving_startup(directory)}
    for role in ("prefill", "decode"):
        if (directory / role).is_dir():
            startup[role] = serving_startup(directory / role)
    return {"run": directory.name, "startup": startup, "gpu_peaks": gpu_peaks(directory), "workloads": groups}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.directory), indent=2))
