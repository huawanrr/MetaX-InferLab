"""Compare completed ablation runs with identical prompts and full streamed outputs."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median


def compare(directory):
    reports = {}
    control = None
    for name in ("baseline", "no_prefix", "small_chunk", "eager"):
        folder = directory / name / "workload"
        summary = json.loads((folder / "summary.json").read_bytes())
        digest = hashlib.sha256((folder / "prompt_ids.json").read_bytes()).hexdigest()
        if summary["prompt_file_sha256"] != digest:
            raise ValueError(f"{name} prompt file changed")
        identity = (digest, summary["seed"], summary["model"], summary["output_tokens"])
        if control is None:
            control = identity
        if identity != control:
            raise ValueError(f"{name} has different prompts or generation settings")
        rows = [json.loads(line) for line in (folder / "requests.jsonl").read_bytes().splitlines()]
        expected = {"warmup": 1, "repeated_prefix": 3, "unique_prefix": 3, "mixed": 12}
        if any(sum(r["case"] == case for r in rows) != n for case, n in expected.items()) or len(rows) != sum(expected.values()):
            raise ValueError(f"{name} has missing or extra request records")
        if not all(r["ok"] and r["usage"]["completion_tokens"] == summary["output_tokens"]
                   and r["usage"]["prompt_tokens"] == r["inputs"] for r in rows):
            raise ValueError(f"{name} contains incomplete streams")
        for case, stats in summary["cases"].items():
            group = [r for r in rows if r["case"] == case]
            if stats["successful_requests"] != len(group) or stats["ttft_p50_ms"] != median(r["ttft_ms"] for r in group):
                raise ValueError(f"{name}/{case} summary disagrees with raw request data")
        reports[name] = summary["cases"]
        late_waves = [r for r in rows if r["case"] == "mixed" and not r["prompt"].startswith("mixed-0-")]
        reports[name]["mixed"]["last_two_waves"] = {
            "requests": len(late_waves),
            "ttft_p50_ms": median(r["ttft_ms"] for r in late_waves),
            "tpot_p50_ms": median(r["tpot_ms"] for r in late_waves),
        }
    return {"model": control[2], "prompt_file_sha256": control[0], "output_tokens": control[3],
            "cases": reports}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(compare(parser.parse_args().directory), indent=2))
