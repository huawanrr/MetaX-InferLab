"""Check a dedicated 31B endpoint's per-worker KV budget, allocated blocks and preemptions.

Snapshot: check_fixed_kv.py --base http://127.0.0.1:18423 --out NEW_DIR --bytes 38654705664
Replay:   check_fixed_kv.py compare --snapshots BEFORE_DIR AFTER_DIR ... --out NEW.json --bytes 38654705664
"""
import argparse
from datetime import datetime, timezone
from decimal import Decimal
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from urllib.error import HTTPError
from urllib.request import urlopen


MODEL = "gemma-4-31B-it"
CONFIG = "vllm:cache_config_info"
PREEMPT = "vllm:num_preemptions_total"
LABEL = re.compile(r'([A-Za-z_]\w*)=("(?:[^"\\]|\\.)*")(,|$)')


def save(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def sample_line(line):
    name, rest = line.split("{", 1)
    labels, scalar = rest.rsplit("}", 1)
    tags, pos = {}, 0
    while pos < len(labels):
        match = LABEL.match(labels, pos)
        if not match or match[1] in tags:
            raise ValueError(f"Malformed or duplicate labels for {name}")
        tags[match[1]] = json.loads(match[2])
        pos = match.end()
    return name, tags, Decimal(scalar.strip())


def inspect(models, metrics, budget):
    model_ids = [entry["id"] for entry in json.loads(models)["data"]]
    if model_ids != [MODEL]:
        raise ValueError(f"Expected one served model {MODEL}, got {model_ids}")
    series = {}
    for line in metrics.decode("utf-8").splitlines():
        if not line.startswith((CONFIG + "{", PREEMPT + "{")):
            continue
        key, labels, value = sample_line(line)
        if labels.get("engine") != "0" or key in series:
            raise ValueError(f"Expected one engine 0 series for {key}")
        series[key] = (labels, value)
    if set(series) != {CONFIG, PREEMPT}:
        raise ValueError("Missing cache configuration or preemption counter")
    config, info_value = series[CONFIG]
    counter, preemptions = series[PREEMPT]
    # The installed cache gauge carries engine=0; the matching counter carries both engine and model.
    if (info_value != 1 or config.get("model_name", MODEL) != MODEL
            or counter.get("model_name") != MODEL or not preemptions.is_finite() or preemptions != 0):
        raise ValueError(f"Cache/model identity or zero-preemption check failed: preemptions={preemptions}")
    if config.get("kv_cache_memory_bytes") != str(budget):
        raise ValueError(f"Expected {budget} KV bytes per worker, got {config.get('kv_cache_memory_bytes')}")
    block_count = config.get("num_gpu_blocks", "")
    if not re.fullmatch(r"[1-9][0-9]*", block_count):
        raise ValueError(f"Missing positive GPU block count: {block_count}")
    return {"model": MODEL, "engine": 0, "kv_cache_memory_bytes": budget, "num_gpu_blocks": int(block_count),
            "num_preemptions_total": 0, "cache_dtype": config.get("cache_dtype"), "block_size": config.get("block_size"),
            "gpu_memory_utilization": config.get("gpu_memory_utilization"),
            "metrics_sha256": sha256(metrics).hexdigest(), "models_sha256": sha256(models).hexdigest()}


def fetch(base, route, folder, filename, compress=False):
    try:
        with urlopen(base.rstrip("/") + route, timeout=15) as reply:
            raw = reply.read()
    except HTTPError as exc:
        (folder / (filename + ".http-error")).write_bytes(exc.read())
        raise
    (folder / filename).write_bytes(gzip.compress(raw, mtime=0) if compress else raw)
    return raw


def snapshot(args):
    args.out.mkdir(parents=True, exist_ok=False)
    timestamp = datetime.now(timezone.utc).isoformat()
    try:
        models = fetch(args.base, "/v1/models", args.out, "models.json")
        metrics = fetch(args.base, "/metrics", args.out, "metrics.prom.gz", compress=True)
        observation = inspect(models, metrics, args.bytes)
        save(args.out / "check.json", {"started_utc": timestamp, "checked_utc": datetime.now(timezone.utc).isoformat(),
                                       "observation": observation})
    except Exception as exc:
        save(args.out / "error.json", {"started_utc": timestamp, "type": type(exc).__name__, "detail": str(exc)})
        raise


def compare(args):
    directories = [path.resolve() for path in args.snapshots]
    if len(directories) < 2 or len(set(directories)) != len(directories):
        raise ValueError("Supply at least two distinct snapshot directories")
    observations = []
    geometry = []
    for path in directories:
        if (path / "error.json").exists():
            raise ValueError(f"Failed observation: {path}")
        record = json.loads((path / "check.json").read_bytes())
        actual = inspect((path / "models.json").read_bytes(), gzip.decompress((path / "metrics.prom.gz").read_bytes()), args.bytes)
        if actual != record["observation"]:
            raise ValueError(f"Replay differs from snapshot: {path}")
        geometry.append((actual["kv_cache_memory_bytes"], actual["num_gpu_blocks"], actual["block_size"], actual["cache_dtype"]))
        observations.append({"arm": path.parent.name, "snapshot": path.name, **record})
    if len(set(geometry)) != 1:
        raise ValueError(f"Different KV pool geometry across snapshots: {geometry}")
    save(args.out, {"identical_pool": True, "kv_cache_memory_bytes": args.bytes, "num_gpu_blocks": geometry[0][1],
                    "snapshots": observations})


def main():
    compare_mode = sys.argv[1:2] == ["compare"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--bytes", required=True, type=int, help="Expected per-worker KV budget in integer bytes")
    if compare_mode:
        parser.add_argument("--snapshots", required=True, type=Path, nargs="+")
    else:
        parser.add_argument("--base", required=True, help="Dedicated vLLM base URL")
    args = parser.parse_args(sys.argv[2:] if compare_mode else sys.argv[1:])
    if args.bytes <= 0:
        parser.error("--bytes must be positive")
    (compare if compare_mode else snapshot)(args)


if __name__ == "__main__":
    main()
