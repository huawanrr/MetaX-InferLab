"""Reconcile completed work with scheduler replay and Prometheus counts."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path


def metric(lines, name):
    return sum(float(line.rsplit(" ", 1)[-1]) for line in lines if line.startswith(name))


def analyze(folder):
    scheduled = [json.loads(line) for line in (folder/"scheduler.jsonl").read_text().splitlines()]
    rounds = []
    for i in range(1, 4):
        data = json.loads((folder/f"round-{i}.json").read_text())
        rows = data["records"]
        jobs = []
        for row in rows:
            # A completion batch of one gets one internal child request ID.
            matches = [s for s in scheduled if s["id"].startswith(row["response_id"])]
            assert len(matches) == 1, (row["response_id"], [s["id"] for s in scheduled])
            job = matches[0]
            assert job["prompt"] == 128 and job["generated"] == 96 and job["frontier"] == 223
            assert job["scheduled"] == job["frontier"] + job["repeated"]
            assert sum(e["computed_before_free"] for e in job["evictions"]) == job["repeated"]
            assert job["preemptions"] == len(job["evictions"])
            assert row["done"]
            jobs.append(job)
        evictions = sum(r["preemptions"] for r in jobs)
        prom_delta = metric(data["after"], "vllm:num_preemptions_total") - metric(data["before"], "vllm:num_preemptions_total")
        assert evictions == prom_delta, (evictions, prom_delta)
        work = sum(r["scheduled"] for r in jobs)
        repeated = sum(r["repeated"] for r in jobs)
        rounds.append({
            "round": i, "burst_ms": data["burst_ms"], "preemptions": evictions, "counter_delta": prom_delta,
            "preempted_requests": sum(bool(r["evictions"]) for r in jobs), "scheduled": work,
            "correct_first_answers": sum(r["first_integer_correct"] for r in rows),
            "unique": sum(r["frontier"] for r in jobs), "repeated": repeated,
            "repeated_fraction_of_scheduled": repeated/work,
            "max_sampled_pool_usage": max(metric(v, "vllm:kv_cache_usage_perc") for _, v in data["samples"]),
            "max_sampled_running": max(metric(v, "vllm:num_requests_running") for _, v in data["samples"]),
            "request_medians_ms": {k: statistics.median(r[k] for r in rows)
                                   for k in ("ttft_ms", "tpot_ms", "e2e_ms")},
            "board_vram_KiB_before": data["board_vram_KiB_before"],
            "board_vram_KiB_after": data["board_vram_KiB_after"],
            "output_sha256_by_prompt": [hashlib.sha256(json.dumps(r["token_ids"]).encode()).hexdigest()
                                        for r in rows],
        })
    return rounds


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    args = parser.parse_args()
    variants = ["pressure", "control"]
    if (args.raw/"pressure-fp8").is_dir():
        variants.append("pressure-fp8")
    result = {variant: analyze(args.raw/variant) for variant in variants}
    assert all((args.raw/variant/"prompts.json").read_bytes() == (args.raw/"control/prompts.json").read_bytes()
               for variant in variants)
    assert all(r["preemptions"] for r in result["pressure"])
    assert all(r["preemptions"] == 0 for r in result["control"])
    result["matching_output_ids_vs_control_per_round"] = {
        variant: [sum(x == y for x, y in zip(a["output_sha256_by_prompt"], b["output_sha256_by_prompt"]))
                  for a, b in zip(result[variant], result["control"])] for variant in variants if variant != "control"
    }
    if "pressure-fp8" in variants:
        result["matching_output_ids_at_equal_64_MiB_per_round"] = [
            sum(x == y for x, y in zip(a["output_sha256_by_prompt"], b["output_sha256_by_prompt"]))
            for a, b in zip(result["pressure-fp8"], result["pressure"])]
    print(json.dumps(result, indent=2))
