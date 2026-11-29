"""Score 16 fixed 128-token continuations and validate their chunk boundaries."""
import argparse
import json
import math
import secrets
from pathlib import Path
from urllib.request import Request, urlopen

from prepare import PARQUET_SHA, PREFIX, SAMPLES, TARGET, tokens_sha


def matched_chunks(trace, tag):
    events = [event for line in trace.read_text(encoding="utf-8").splitlines()
              if (event := json.loads(line))["request"] == tag]
    chunks = [[event["start"], event["end"]] for event in events]
    expected = [[i, i + 64] for i in range(0, PREFIX + TARGET, 64)]
    if chunks != expected or any(e["prompt_tokens"] != PREFIX + TARGET or e["preemptions"]
                                 for e in events):
        raise ValueError(f"{tag}: expected four contiguous 64-query chunks, observed {chunks}")
    return chunks


def score_sample(args, window, tag):
    ids = window["token_ids"]
    if len(ids) != PREFIX + TARGET or (
        tokens_sha(ids), tokens_sha(ids[:PREFIX]), tokens_sha(ids[PREFIX:])
    ) != (window["window_sha256"], window["prefix_sha256"], window["target_sha256"]):
        raise ValueError("Invalid private sample length or hash")
    payload = {"model": args.model, "prompt": ids, "temperature": 0, "max_tokens": 1,
               "request_id": tag, "prompt_logprobs": 1, "return_token_ids": True,
               "add_special_tokens": False, "seed": 1751}
    request = Request(args.base_url.rstrip("/") + "/v1/completions", json.dumps(payload).encode(),
                      {"Content-Type": "application/json", "X-Request-Id": tag})
    with urlopen(request, timeout=args.timeout) as stream:
        response = json.load(stream)
    choice = response["choices"][0]
    if response["usage"]["prompt_tokens"] != len(ids) or choice["prompt_token_ids"] != ids:
        raise ValueError(f"{tag}: server input differs from the fixed window")
    distributions = choice["prompt_logprobs"]
    if len(distributions) != len(ids):
        raise ValueError(f"{tag}: expected one distribution per prompt position")
    scores = []
    for pos in range(PREFIX, PREFIX + TARGET):
        item = distributions[pos].get(str(ids[pos]))
        if isinstance(item, dict):
            item = item["logprob"]
        if not isinstance(item, (int, float)) or not math.isfinite(item) or item > 1e-6:
            raise ValueError(f"{tag}: invalid reference log probability at position {pos}")
        scores.append(item)
    # Explicit public fields. Never serialize request/response payloads or token IDs.
    public_fields = ("sample", "article_rows", "eligible_rank", "article_sha256", "article_tokens",
                     "offset", "window_sha256", "prefix_sha256", "target_sha256")
    return {**{k: window[k] for k in public_fields}, "request": tag,
            "chunks": matched_chunks(args.trace, tag), "gold_logprobs": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--label", choices=["bf16", "fp8"], required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    data = json.loads(args.samples.read_text(encoding="utf-8"))
    manifest, windows = data["manifest"], data["samples"]
    if (manifest["parquet_sha256"] != PARQUET_SHA or manifest["prefix_tokens"] != PREFIX
            or manifest["target_tokens"] != TARGET or [w["sample"] for w in windows] != list(range(SAMPLES))
            or len({w["article_sha256"] for w in windows}) != SAMPLES):
        raise ValueError("Samples must be the 16 distinct pinned WikiText test articles")
    run = secrets.token_hex(6)
    observed = []
    for window in windows:
        tag = f"wikitext2-{run}-{window['sample']:02d}"
        observed.append(score_sample(args, window, tag))
        print(f"Validated window {len(observed)}/{SAMPLES}", flush=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump({"label": args.label, "model": args.model, "manifest": manifest,
                   "method": "reference token raw log probability under four 64-query prefill chunks",
                   "samples": observed}, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
