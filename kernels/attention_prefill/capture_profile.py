"""Warm an 8K request, then collect an independent four-rank device profile."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/serving"))
from scheduler_probe import CORPUS, post, stream_request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    model = "gemma-4-31B-it"
    with post(args.base + "/tokenize", {"model": model, "prompt": CORPUS,
                                      "add_special_tokens": False}, 60) as stream:
        vocabulary = json.load(stream)["tokens"]
    prompt = random.Random(9126).choices(vocabulary, k=8192)
    encoded = json.dumps(prompt).encode()
    (args.out / "prompt.json").write_bytes(encoded)
    options = SimpleNamespace(model=model, timeout=600, seed=9126, output_tokens=2)
    records = []
    for phase in ("warmup", "profile"):
        if phase == "profile":
            with post(args.base + "/start_profile", {}, 120) as response:
                response.read()
        try:
            salt = "attention-profile-" + uuid.uuid4().hex
            start = datetime.now(timezone.utc).isoformat()
            row = {"phase": phase, "start_utc": start, "cache_salt": salt,
                   **stream_request(args.base, options, prompt, salt)}
            row["end_utc"] = datetime.now(timezone.utc).isoformat()
            records.append(row)
            (args.out / "requests.json").write_text(json.dumps({
                "model": model, "prompt_sha256": hashlib.sha256(encoded).hexdigest(),
                "timing_scope": "instrumented profile evidence, excluded from service A/B",
                "requests": records}, indent=2) + "\n", encoding="utf-8")
            if not row["ok"]:
                raise RuntimeError(row["error"])
        finally:
            if phase == "profile":
                with post(args.base + "/stop_profile", {}, 180) as response:
                    response.read()


if __name__ == "__main__":
    main()
