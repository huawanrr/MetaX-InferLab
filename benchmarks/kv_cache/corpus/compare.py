"""Recompute paired natural-log losses on identical reference tokens."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from prepare import PARQUET_SHA, PREFIX, SAMPLES, TARGET


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def mean(values):
    return math.fsum(values) / len(values)


def compare(a, b):
    if (a["label"], b["label"]) != ("bf16", "fp8") or a["model"] != b["model"]:
        raise ValueError("Expected BF16 and FP8 arms from one served model")
    if a["manifest"] != b["manifest"] or a["manifest"]["parquet_sha256"] != PARQUET_SHA:
        raise ValueError("Dataset or tokenizer differs")
    expected = [[i, i + 64] for i in range(0, PREFIX + TARGET, 64)]
    first, second, articles, windows = [], [], set(), []
    for i, (left, right) in enumerate(zip(a["samples"], b["samples"], strict=True)):
        keys = ("article_sha256", "window_sha256", "prefix_sha256", "target_sha256",
                "article_rows", "offset", "eligible_rank", "article_tokens")
        if left["sample"] != i or right["sample"] != i or any(left[k] != right[k] for k in keys):
            raise ValueError(f"Window {i} has inconsistent position or identity")
        if left["chunks"] != expected or right["chunks"] != expected:
            raise ValueError(f"Window {i} has unexpected scheduled query boundaries")
        la, lb = left["gold_logprobs"], right["gold_logprobs"]
        if len(la) != TARGET or len(lb) != TARGET or any(
                not math.isfinite(x) or x > 1e-6 for x in la + lb):
            raise ValueError(f"Window {i} has invalid reference scores")
        first.extend(la)
        second.extend(lb)
        articles.add(left["article_sha256"])
        windows.append({"sample": i, "bf16_mean_nll": -mean(la), "fp8_mean_nll": -mean(lb),
                        "fp8_minus_bf16_mean_nll": mean([x - y for x, y in zip(la, lb)])})
    if len(windows) != SAMPLES or len(articles) != SAMPLES:
        raise ValueError("Expected 16 distinct paired articles")
    delta = [x - y for x, y in zip(first, second)]
    bf16, fp8 = -mean(first), -mean(second)
    return {"model": a["model"], "articles": SAMPLES, "paired_tokens": len(delta),
            "bf16": {"mean_nll": bf16, "sample_ppl": math.exp(bf16)},
            "fp8": {"mean_nll": fp8, "sample_ppl": math.exp(fp8)},
            "fp8_minus_bf16_mean_nll": mean(delta), "fp8_over_bf16_sample_ppl": math.exp(mean(delta)),
            "mean_absolute_token_nll_delta": mean([abs(d) for d in delta]),
            "median_absolute_token_nll_delta": median(abs(d) for d in delta),
            "fp8_token_loss_higher_equal_lower": [sum(d > 0 for d in delta), sum(d == 0 for d in delta),
                                                   sum(d < 0 for d in delta)],
            "windows": windows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bf16", type=Path, required=True)
    parser.add_argument("--fp8", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = json.dumps(compare(read(args.bf16), read(args.fp8)), indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf-8") as file:
            file.write(result + "\n")
    else:
        print(result)


if __name__ == "__main__":
    main()
