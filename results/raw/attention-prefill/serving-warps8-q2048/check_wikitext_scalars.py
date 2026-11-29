"""Recompute public WikiText summaries from published fixed-position NLLs without token IDs."""
import argparse
import json
from math import ceil, floor, fsum, isclose
from pathlib import Path


def check(summary, rows):
    assert len(rows) == summary["positions"] > 0
    left = [r["baseline_nll"] for r in rows]
    right = [r["candidate_nll"] for r in rows]
    delta = [b - a for a, b in zip(left, right, strict=True)]
    assert all(r["candidate_minus_baseline_nll"] == d for r, d in zip(rows, delta, strict=True))
    ordered = sorted(map(abs, delta))
    for field, values in (("baseline_mean_nll", left), ("candidate_mean_nll", right),
                          ("mean_delta_nll", delta), ("mean_absolute_delta_nll", ordered)):
        assert isclose(fsum(values)/len(values), summary[field], rel_tol=1e-13, abs_tol=1e-15), field
    for name, q in (("p50", .50), ("p95", .95), ("p99", .99), ("max", 1.0)):
        k = (len(rows) - 1) * q
        lower = ordered[floor(k)]
        val = lower + (k - floor(k)) * (ordered[ceil(k)] - lower)
        assert isclose(val, summary["absolute_delta_nll"][name], rel_tol=1e-13, abs_tol=1e-15)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("comparison", type=Path)
    data = json.loads(cli.parse_args().comparison.read_bytes())
    assert [d["sample"] for d in data["documents"]] == [0, 5, 9, 14]
    expected = [(block, p) for block, start in ((1, 1920), (2, 3968)) for p in range(start, start + 128)]
    rows = []
    for doc in data["documents"]:
        scores = doc["per_token"]
        assert [(s["block"], s["position"]) for s in scores] == expected
        assert all("token_id" not in s for s in scores)
        check(doc["summary"], scores)
        for idx, group in enumerate(doc["block_summaries"], 1):
            check(group, [r for r in scores if r["block"] == idx])
        a, b = (doc["greedy_output_ids_sha256_le_uint32"][role] for role in ("blockm32_q2048", "warps8_q2048"))
        assert set(doc["greedy_output_lengths"].values()) == {64}
        first = doc["first_different_index"]
        assert (first is None and a == b and doc["matching_prefix_length"] == 64
                or a != b and type(first) is int and 0 <= first == doc["matching_prefix_length"] < 64)
        rows.extend(scores)
    check(data["summary"], rows)
    for idx, group in enumerate(data["block_summaries"], 1):
        check(group, [r for r in rows if r["block"] == idx])
    print(json.dumps(data["summary"], indent=2))


if __name__ == "__main__":
    main()
