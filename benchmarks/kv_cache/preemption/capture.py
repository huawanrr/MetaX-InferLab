"""Extract run times, pool geometry and installed source identity from a completed service."""
import argparse
import datetime
import hashlib
import importlib.metadata
import importlib.util
import json
import re
from pathlib import Path


def capture(directory):
    root = Path(importlib.util.find_spec("vllm").origin).parent
    sources = ["v1/core/sched/scheduler.py", "v1/core/kv_cache_manager.py", "v1/metrics/loggers.py"]
    log = (directory/"stdout.log").read_text(errors="replace")
    evidence = [line.split(") INFO ", 1)[-1] for line in log.splitlines()
                if any(s in line for s in ("GPU KV cache size:", "Model loading took ",
                                           "Using fp8", "Using FP8", "KV cache scaling factor"))]
    info = {"service_start": (directory/"start.txt").read_text().strip(), "startup_log_excerpts": evidence,
            "source_sha256": {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in sources},
            "package_versions": {p: importlib.metadata.version(p) for p in ("torch", "vllm", "vllm-metax")},
            "round_written_utc": {}, "pool_bytes_per_card": int(re.search(r"--kv-cache-memory-bytes (\d+)",
                 (directory/"command.sh").read_text()).group(1))}
    for path in sorted(directory.glob("round-*.json")):
        info["round_written_utc"][path.stem] = datetime.datetime.fromtimestamp(
            path.stat().st_mtime, datetime.timezone.utc).isoformat()
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(capture(args.directory), indent=2))
