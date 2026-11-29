"""Recheck the three saved runs and regenerate comparison.json (no GPU needed)."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_scheduler(path):
    records = [json.loads(row) for row in path.read_text().splitlines()]
    groups = {}
    for label, window in [("warmup", range(12, 13)), ("measured", range(13, 16))]:
        values = [r["values"] for r in records if r["finished_waves_at_poll_start"] in window]
        assert values
        groups[label] = {"samples": len(values), "max_usage_fraction": max(v["kv_cache_usage_perc"] for v in values),
                         "max_running": max(v["num_requests_running"] for v in values),
                         "max_waiting": max(v["num_requests_waiting"] for v in values),
                         "preemption_counter_range": [min(v["num_preemptions_total"] for v in values),
                                                      max(v["num_preemptions_total"] for v in values)]}
    return {"sampled_utc": [records[0]["utc"], records[-1]["utc"]], "samples": len(records),
            "last_observation": records[-1]["values"], "2048_c4": groups}


def matched_boundaries(waves):
    def count(snapshot, key):
        return sum(float(line.rsplit(" ", 1)[1]) for line in snapshot["lines"]
                   if line.startswith(f"vllm:{key}{{"))

    boundaries = []
    for wave in waves:
        n, c = wave["inputs"], wave["concurrency"]
        expected = {"request_prompt_tokens_count": c, "request_prompt_tokens_sum": c * n,
                    "request_generation_tokens_sum": c * 128, "num_preemptions_total": 0}
        delta = {key: count(wave["after"], key) - count(wave["before"], key) for key in expected}
        boundaries.append({"inputs": n, "concurrency": c, "repeat": wave["repeat"],
                           "delta": delta, "matches_request_and_token_totals_without_preemption": delta == expected})
    return boundaries


def check_arm(name, cut):
    arm = ROOT / name
    ranks = [read(arm / "worker" / f"rank-{i}.json") for i in range(2)]
    for i, (rank, left, right) in enumerate(zip(ranks, [0, cut], [cut, 60])):
        assert rank["rank"] == i and rank["partition"] == f"{cut},{60 - cut}"
        assert rank["modules"] == [{"module": "language_model.model", "start": left, "end": right}]
        assert 0 < rank["allocated_bytes"] <= rank["reserved_bytes"]
        assert 0 < rank["kv_tensor_bytes"] <= 4 * 1024**3 and rank["kv_blocks"] > 0
    assert ranks[0]["kv_blocks"] == ranks[1]["kv_blocks"]
    assert read(arm / "semantic.json")["choices"][0]["message"]["content"].strip() == "42"
    probe = read(arm / "probe/summary.json")["cases"]["512:32"]
    assert probe["warmup_ok"] and probe["succeeded"] == probe["attempted"] == 3
    prompts = read(arm / "bursts/prompts.json")
    assert set(prompts) == {"512", "2048"}
    assert all(len(rows) == 4 and len({tuple(row) for row in rows}) == 4 and
               all(len(row) == int(size) for row in rows) for size, rows in prompts.items())
    requests = [json.loads(line) for line in (arm / "bursts/requests.jsonl").read_text().splitlines()]
    waves = read(arm / "bursts/summary.json")
    assert len(waves) == 16 and len(requests) == 40
    shapes = {}
    for inputs in (512, 2048):
        for concurrency in (1, 4):
            here = [w for w in waves if (w["inputs"], w["concurrency"]) == (inputs, concurrency)]
            assert [w["repeat"] for w in here] == [0, 1, 2, 3]
            measured = []
            for w in here:
                rows = [r for r in requests if (r["inputs"], r["concurrency"], r["repeat"]) ==
                        (inputs, concurrency, w["repeat"])]
                assert Counter(r["index"] for r in rows) == Counter(range(concurrency))
                assert w["phase"] == ("measured" if w["repeat"] else "warmup")
                intervals = []
                for r in rows:
                    assert r["ok"] and r["usage"]["prompt_tokens"] == inputs
                    sizes = [n for _, n in r["chunks_ms_and_tokens"]]
                    assert r["usage"]["completion_tokens"] == sum(sizes) == 128
                    assert all(n >= 1 for n in sizes)
                    arrivals = [t for t, _ in r["chunks_ms_and_tokens"]]
                    assert arrivals == sorted(arrivals)
                    assert r["ttft_ms"] == arrivals[0] and r["tpot_ms"] == (arrivals[-1] - arrivals[0]) / 127
                    if all(n == 1 for n in sizes):
                        assert r["itl_ms"] == [b-a for a, b in zip(arrivals, arrivals[1:])]
                        intervals.extend(r["itl_ms"])
                    else:
                        assert r["itl_ms"] is None
                coalesced = sum(r["itl_ms"] is None for r in rows)
                assert w["requests_with_coalesced_tokens"] == coalesced
                assert w["itl_intervals"] == (0 if coalesced else len(intervals))
                assert w["ttft_ms"] == median(r["ttft_ms"] for r in rows)
                assert w["tpot_ms"] == median(r["tpot_ms"] for r in rows)
                assert w["output_tokens_per_s"] == 128 * concurrency / w["wall_s"]
                if w["repeat"]:
                    measured.append(w)
            keys = ("output_tokens_per_s", "ttft_ms", "tpot_ms")
            shapes[f"{inputs}/c{concurrency}"] = {
                "measured_requests": 3 * concurrency,
                "medians": {key: median(w[key] for w in measured) for key in keys},
                "ranges": {key: [min(w[key] for w in measured), max(w[key] for w in measured)]
                           for key in keys},
                "requests_with_coalesced_tokens": sum(w["requests_with_coalesced_tokens"] for w in measured),
                "wave_eligible_itl_intervals": sum(w["itl_intervals"] for w in measured),
                "wave_itl_p95_median_ms": median(w["itl_ms"]["p95"] for w in measured)
                if all(w["itl_intervals"] for w in measured) else None,
            }
    digest = hashlib.sha256((arm / "bursts/prompts.json").read_bytes()).hexdigest()
    return {"ranks": ranks, "fixed_prompts_sha256": digest, "shapes": shapes}


def main():
    names = ("30-30", "36-24", "30-30-isolated")
    result = {name: check_arm(name, cut) for name, cut in zip(names, (30, 36, 30))}
    a, b = result["30-30-isolated"], result["36-24"]
    for name in ("36-24", "30-30-isolated"):
        result[name]["scheduler"] = summarize_scheduler(ROOT / name / "scheduler-metrics.jsonl")
    a["wave_metric_deltas"] = matched_boundaries(read(ROOT / "30-30-isolated/bursts/summary.json"))
    assert len({result[name]["fixed_prompts_sha256"] for name in names}) == 1
    cmd_lines = [(ROOT / name / "server/command.sh").read_text().splitlines() for name in names]
    assert all(len([line for line in cmd if line.startswith("exec vllm serve ")]) == 1 for cmd in cmd_lines)
    assert len({line for cmd in cmd_lines for line in cmd if line.startswith("exec vllm serve ")}) == 1
    result["36-24_change_from_isolated_30-30_percent"] = {
        shape: {k: (b["shapes"][shape]["medians"][k] / v - 1) * 100
                for k, v in baseline["medians"].items()} for shape, baseline in a["shapes"].items()}
    (ROOT / "comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
