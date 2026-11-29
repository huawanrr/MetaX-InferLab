"""Recalculate event medians and read each Kineto trace and compiler record from the original archive."""
import argparse
from collections import Counter
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import median
import tarfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify(archive):
    roles = ("baseline", "warps8_q2048")
    with tarfile.open(archive) as tar:
        files = {entry.name: tar.extractfile(entry).read() for entry in tar if entry.isfile()}
    manifest = json.loads(files["postrun/files.json"])
    assert set(files) == set(manifest) | {"postrun/files.json"}
    for name, record in manifest.items():
        assert len(files[name]) == record["bytes"] and digest(files[name]) == record["sha256"]
    source = json.loads(files["postrun/source-commit.json"])
    for name, sha in source["frozen_files_at_commit"].items():
        assert digest(files["run/source/" + name]) == sha
    assert files["run/status"].strip() == b"0" and b"process_count=0" in files["run/steps/after.stdout"]
    cpu, _ = json.JSONDecoder().raw_decode(files["run/steps/check-cpu.stdout"].decode().lstrip())
    assert (cpu["cases"], cpu["targets"], cpu["fallbacks"]) == (38, 7, 31)
    mapping = json.loads(files["postrun/cache-index.json"])
    with tarfile.open(fileobj=io.BytesIO(files["postrun/compiled-cache.tar.gz"])) as t:
        cache = {m.name:t.extractfile(m).read() for m in t if m.isfile()}
    for key, info in mapping.items():
        for filename, sha in info["files"].items():
            assert digest(cache[key + "/" + filename]) == sha
        meta = json.loads(cache[key + "/" + info["kernel"] + ".json"])
        assert meta["hash"] == key and all(meta[k] == expected for k, expected in info["metadata"].items())
    rows = []
    for suite in ("smoke", "long"):
        results = json.loads(files[f"run/{suite}/measurements.json"])
        assert results["status"] == "passed" and (results["rounds"], results["calls"], results["warmup"]) == (8, 3, 3)
        assert len(results["cases"]) == (8 if suite == "smoke" else 3)
        for case in results["cases"]:
            name = case["name"]
            active = max(case["queries"]) == 2048 and case["head_dim"] == 512 and case["page"] == 32
            assert active == case["warps8_q2048_active"]
            assert case["status"] == "pass" and case["different_output_bitpatterns_between_variants"] == 0
            assert case["different_output_elements_between_variants"] == case["max_absolute_difference_between_variants"] == 0
            assert Counter(map(tuple, case["round_order"])) == {roles:4, roles[::-1]:4}
            timings, devices, hashes, per_round = [], [], [], []
            left, right = (case["variants"][k] for k in roles)
            for a, b in zip(left["inspection_launches"], right["inspection_launches"], strict=True):
                expected = dict(a["full_launch"])
                if active:
                    assert "num_warps" not in expected and (expected["BLOCK_M"], expected["BLOCK_Q"], expected["TILE_SIZE"]) == (32,4,16)
                    expected["num_warps"] = 8
                    assert [x["compiler"]["num_warps"] for x in (a,b)] == [4,8]
                assert expected == b["full_launch"] and (a["grid"],a["kernel"]) == (b["grid"],b["kernel"])
                assert (a["compiled_hash"] != b["compiled_hash"]) == active
            for role in roles:
                data = case["variants"][role]
                events = data["event_us_per_call"]
                assert len(events) == 8 and all(math.isfinite(n) and n > 0 for n in events)
                assert median(events) == data["event_median_us"] and data["nonfinite_elements"] == 0
                assert data["relative_l2_error_vs_cpu"] <= .02
                timings.append(median(events)/1000)
                per_round.append(events)
                trace = json.loads(gzip.decompress(files[f"run/{suite}/" + data["trace"]]))
                kernels = sorted((e for e in trace["traceEvents"] if e.get("cat") == "kernel" and e.get("ph") == "X"),
                                 key=lambda e:e["ts"])
                devices.append(sum(e["dur"] for e in kernels)/1000)
                observed = []
                for raw, summary, compiled in zip(kernels, data["kineto_device_events"], data["inspection_launches"], strict=True):
                    assert raw["name"] == summary["name"] and raw["dur"] == summary["duration_us"]
                    assert raw["args"]["block"] == summary["block"] and raw["args"]["grid"] == summary["grid"]
                    key = compiled["compiled_hash"]
                    assert [suite,name,role] in mapping[key]["observations"]
                    assert compiled["compiler"] == mapping[key]["metadata"]
                    if active:
                        assert summary["block"] == [64 * compiled["compiler"]["num_warps"], 1, 1]
                        assert compiled["compiler"]["shared"] == 65536
                    observed.append(key)
                hashes.append(observed)
            rows.append({"suite":suite, "case":name, "active":active, "BF16_elements":sum(case["queries"]) * case["query_heads"] * case["head_dim"],
                         "reported_different_bitpatterns":0, "event_median_ms":timings,
                         "median_speed_ratio":timings[0]/timings[1], "event_time_reduction_pct":100*(1-timings[1]/timings[0]),
                         "paired_event_speed_ratios":[a/b for a,b in zip(*per_round, strict=True)],
                         "raw_kineto_kernel_sum_ms":devices, "compiled_hashes":hashes})
    return {"scope":"One C500. Times are baseline and candidate, in that order. Event medians are recalculated from eight rounds. "
                    "Device durations are read from separate original Kineto traces. BF16 equality uses the captured runtime integer-view bit mismatch counters; full output tensors were not recorded.",
            "attempt_sha256":digest(archive.read_bytes()),"run_files":sum(not n.startswith("postrun/") for n in manifest),
            "commit":source["revision"],"frozen_source_files":len(source["frozen_files_at_commit"]),
            "compiler_hash_count":len(mapping), "compiler_cache_files":len(cache), "cpu_cases":cpu["cases"], "cases":rows}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("--output",type=Path)
    args=cli.parse_args()
    result = json.dumps(verify(args.archive),indent=2) + "\n"
    if args.output:
        with args.output.open("x",encoding="utf-8",newline="\n") as out:
            out.write(result)
    else:
        print(result,end="")
