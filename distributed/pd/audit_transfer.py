"""Verify Mooncake serving rounds against both endpoint counters."""

import argparse
import hashlib
import json
import re
from pathlib import Path


SOURCES = {"local_compute", "local_cache_hit", "external_kv_transfer"}


def read_counters(path):
    raw = path.read_bytes()
    lines = [line for line in raw.decode().splitlines()
             if line.startswith("vllm:prompt_tokens_by_source_total{")]
    values = {}
    for line in lines:
        source = re.search(r'source="([^"]+)"', line)[1]
        values[source] = values.get(source, 0) + int(float(line.rsplit(" ", 1)[1]))
    if set(values) != SOURCES:
        raise ValueError(f"Unexpected counter set in {path}: {values}")
    return {"file": path.name, "sha256": hashlib.sha256(raw).hexdigest(), "lines": lines}, values


def audit(root):
    rounds = []
    for before in sorted((root / "bench").glob("i*_r*.before.prom")):
        if ".prefill." in before.name:
            continue
        stem = before.name.removesuffix(".before.prom")
        client = json.loads((root / "bench" / f"{stem}.json").read_text())
        item = {"round": stem, "completed": client["completed"], "failed": client["failed"],
                "measured_input_tokens": client["total_input_tokens"],
                "measured_output_tokens": client["total_output_tokens"]}
        for role, prefix in [("prefill", f"{stem}.prefill"), ("decode", stem)]:
            start_raw, start = read_counters(before.with_name(f"{prefix}.before.prom"))
            end_raw, end = read_counters(before.with_name(f"{prefix}.after.prom"))
            delta = {source: end[source] - start[source] for source in sorted(SOURCES)}
            if min(delta.values()) < 0:
                raise ValueError(f"Counter reset in {stem}/{role}")
            item[role] = {"delta": delta, "before": start_raw, "after": end_raw}
        p, d = [item[role]["delta"] for role in ("prefill", "decode")]
        if not (sum(p.values()) == sum(d.values()) >= item["measured_input_tokens"]
                and p["local_compute"] > 0 and d["external_kv_transfer"] > 0
                and d["local_compute"] == 0 and item["completed"] > 0 and item["failed"] == 0):
            raise ValueError(f"Consumer-side acceptance failed in {stem}")
        rounds.append(item)
    if not rounds:
        raise ValueError("No paired benchmark snapshots")
    raw = (root / "prefill" / "stdout.log").read_bytes()
    events = [line[line.index("KV Transfer metrics:"):] for line in raw.decode(errors="replace").splitlines()
              if "KV Transfer metrics: Num successful transfers=" in line]
    if not any(re.search(r"Num successful transfers=[1-9]", line) for line in events):
        raise ValueError("No positive transfer events in producer log")
    return {"experiment": root.name, "rounds": rounds,
            "sender_log_sha256": hashlib.sha256(raw).hexdigest(), "sender_windows": events}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit(args.experiment_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
