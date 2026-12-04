"""Recompute the mixed-window microbenchmark summary from both intact attempts."""
import argparse
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import tarfile


HERE = Path(__file__).resolve().parent
SOURCES = {
    "baseline": "26efa2bd6370bf968b51d69b90a5353b4fedd4df426a2b1bcb75308a5221275d",
    "mixed_window_stage1_q2048": "809573cd4e2ecc059505f892609ea8fd886029513bc5f140705ba3426b4927af",
}
TARGET_HASHES = (
    "4b50cb704850aa8ceac69d16cdfdf5ad222187bca32d73250436da781141c52b",
    "4df4c60ed7e486e9af9259e367094ce03e470c9f5dab243c4c80e9cf091f0e96",
)
ATTEMPTS = {
    "c4-mixed-micro-7muOA5": (395844, "562b39b2349c8a8f25d95d8463d00210ee995ebc9cc8969c9a451e215355dbde"),
    "c4-mixed-micro-fixed-DYwexY": (1356924, "f393da932954bfb59b82c33abade6f4fdb7e548593f9ad4e22676d8752ea6444"),
}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def trace_events(raw, launches):
    events = json.loads(gzip.decompress(raw))["traceEvents"]
    kernels = sorted((e for e in events if e.get("cat") == "kernel" and e.get("ph") == "X"), key=lambda e: e["ts"])
    need(len(kernels) == len(launches), "Wrong number of recorded device events")
    for event, launch in zip(kernels, launches, strict=True):
        args, meta = event["args"], launch["compiler"]
        grid = launch["grid"] + [1] * (3 - len(launch["grid"]))
        need(event["dur"] > 0 and launch["kernel"] in event["name"]
             and args["block"] == [meta["num_warps"] * 64, 1, 1]
             and args["grid"] == grid and args["shared memory"] == meta["shared"], "Trace launch differs")
    return len(kernels)


def replay_timing(row, index):
    arms = list(SOURCES)
    metrics = ("event_us", "host_us")
    need(len(row["timing"]) == 3, "Expected three crossed rounds")
    for turn, record in enumerate(row["timing"]):
        order = arms if (turn + index) % 2 == 0 else arms[::-1]
        steps = record["steps"]
        need(record["round"] == turn + 1 and [s["arm"] for s in steps] == order + order[::-1]
             and all(math.isfinite(s[m]) and s[m] > 0 for s in steps for m in metrics), "Invalid round order or duration")
        for arm in arms:
            expected = {m: median(s[m] for s in steps if s["arm"] == arm) for m in metrics}
            need(record["per_arm"][arm] == expected, "Round median differs")
    medians = {arm: {m: median(r["per_arm"][arm][m] for r in row["timing"]) for m in metrics} for arm in arms}
    need(row["median_us"] == medians, "Run median differs")
    return medians


def replay(name, size, digest):
    path = HERE / f"{name}.tar.gz"
    need(path.stat().st_size == size and sha256(path.read_bytes()).hexdigest() == digest, "Archive identity differs")
    with tarfile.open(path, "r:gz") as tar:
        # Read each member once. No archived program is executed or extracted.
        members = {m.name: tar.extractfile(m).read() for m in tar if m.isfile()}

    def raw(rel):
        return members[f"{name}/run/{rel}"]

    def obj(rel):
        return json.loads(raw(rel))

    sources = {}
    for line in raw("source.sha256").decode().splitlines():
        hash_value, file = line.split("  ", 1)
        need(sha256(raw(f"source/{file}")).hexdigest() == hash_value, f"Changed frozen source {file}")
        sources[file] = hash_value
    cpu = obj("cpu-launches.json")
    modules = obj("modules/manifest.json")
    need(len(sources) == 15 and modules["modules"] == cpu["source_sha256"] == SOURCES
         and cpu["cases"] == len(cpu["rows"]) == 121 and cpu["target_cases"] == 10, "Source or CPU replay identity differs")
    for arm, digest in SOURCES.items():
        need(sha256(raw(f"modules/{arm}/triton_unified_attention.py")).hexdigest() == digest, "Module mismatch")
    need(raw("release.status").strip() == b"0" and b"no process found" in raw("after.processes.txt"), "GPU release missing")
    report = obj("measurements/measurements.json")
    status = int(raw("status"))
    result = {"archive": path.name, "sha256": ATTEMPTS[name][1], "bytes": size, "status": status,
              "source_commit": raw("checkout-head.txt").decode().strip(), "modules": SOURCES,
              "cpu_cases": 121, "cpu_targets": 10, "release_status": 0}
    if status:
        row, = report["cases"]
        control = row["variants"]["baseline"]["launches"][0]
        need(status == 1 and row["stage"] == "launch_validation" and report["status"] == "failed"
             and row["error"] == "ValueError: Target control differs from the real observed mixed launch"
             and type(control["full_launch"]["softcap"]) is float and "timing" not in row, "Unexpected initial failure")
        return {**result, "failure": row["error"], "softcap_type": "float", "control_hash": control["compiled_hash"]}

    need(report["status"] == "passed" and len(report["cases"]) == 20
         and (report["rounds"], report["calls_per_leg"], report["warmup_calls_per_arm"]) == (3, 3, 3), "Incomplete device run")
    rows, traced_kernels = [], 0
    for index, row in enumerate(report["cases"]):
        outputs, expected = row["bf16_bits"], sum(row["queries"]) * 8 * row["head_dim"]
        need(row["status"] == "passed" and outputs == {"elements": expected, "mismatches": 0}, "BF16 word mismatch")
        variants = row["variants"]
        for arm in SOURCES:
            data = variants[arm]
            need(data["fp32"]["nonfinite"] == 0 and data["fp32"]["relative_l2"] <= report["max_relative_l2"], "FP32 gate failed")
            traced_kernels += trace_events(raw(f"measurements/{data['trace']}"), data["launches"])
            for launch, cache in zip(data["launches"], data["cache_artifacts"], strict=True):
                for file, value in cache["files"].items():
                    artifact = raw(f"measurements/compiler-cache/{launch['compiled_hash']}/{file}")
                    need(sha256(artifact).hexdigest() == value, f"Compiler file mismatch {file}")
        control, candidate = (variants[arm]["launches"] for arm in SOURCES)
        if row["target"]:
            a, = control
            b, = candidate
            need((a["compiled_hash"], b["compiled_hash"]) == TARGET_HASHES and a["grid"] == b["grid"]
                 and a["compiler"] == {"shared": 58368, "num_stages": 3, "num_warps": 4, "num_ctas": 1}
                 and b["compiler"] == {"shared": 25600, "num_stages": 1, "num_warps": 4, "num_ctas": 1}
                 and type(a["full_launch"]["softcap"]) is int
                 and (a["full_launch"] | {"num_stages": 1}) == b["full_launch"], "Mixed launch differs beyond stage")
        else:
            need(control == candidate, "A fallback launch changed")
        medians = replay_timing(row, index)
        reduction = 1 - medians[list(SOURCES)[1]]["event_us"] / medians["baseline"]["event_us"]
        rows.append({"case": row["name"], "queries": row["queries"], "lengths": row["lengths"], "target": row["target"],
                     "bf16_elements": expected, "bf16_mismatches": 0, "median_us": medians, "event_reduction": reduction})
    need(sum(r["target"] for r in rows) == 9, "Expected nine target cases and eleven fallbacks")
    return {**result, "gpu_cases": len(rows), "target_cases": 9, "bf16_words": sum(r["bf16_elements"] for r in rows),
            "device_kernels": traced_kernels, "target_compiled_hashes": dict(zip(SOURCES, TARGET_HASHES)), "cases": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    records = {name: replay(name, *meta) for name, meta in ATTEMPTS.items()}
    with args.output.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(records, out, indent=2, ensure_ascii=False, allow_nan=False)
        out.write("\n")
