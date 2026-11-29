"""Compare two full-model KV runs using their actual worker allocations and prompt files."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "kv_estimator"))
from estimate import estimate


def read(path):
    return json.loads(path.read_bytes())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def arm_summary(run, dtype, config):
    perf = run / "performance"
    manifest = read(perf / "summary.json")
    prompts = perf / "prompt_ids.json"
    digest = hashlib.sha256(prompts.read_bytes()).hexdigest()
    check(digest == manifest["prompt_file_sha256"], f"{run.name}: prompt hash mismatch")
    records = [json.loads(s) for s in (perf / "requests.jsonl").read_text(encoding="utf-8").splitlines()]
    layout = [(r["case"], r["prompt"], r["inputs"]) for r in records]
    for row in records:
        usage = row["usage"]
        check(row["ok"] and usage["completion_tokens"] == 24 and usage["prompt_tokens"] == row["inputs"],
              f"{run.name}: incomplete request")
    check(len(records) == 19 and layout[0][0] == "warmup", f"{run.name}: unexpected workload")
    log = run / "server" / "startup.excerpt.txt"
    if not log.is_file():
        log = run / "server" / "stdout.log"
    capacities = set(re.findall(r"GPU KV cache size: ([\d,]+) tokens", log.read_text(encoding="utf-8")))
    check(len(capacities) == 1, f"{run.name}: expected one capacity declaration")
    capacity = int(capacities.pop().replace(",", ""))
    ranks = []
    for rank in (0, 1):
        sample = read(run / "worker" / f"rank-{rank}.json")
        check(sample["model_dtype"] == "torch.bfloat16" and sample["configured_cache_dtype"] == dtype,
              f"{run.name}: dtype mismatch")
        check(len(sample["layers"]) == len(config["text_config"]["layer_types"]) and
              len(sample["layers"]) == len(sample["bound_views"]), f"{run.name}: missing layer data")
        check({r["cache_dtype"] for r in sample["layers"].values()} == {dtype}, f"{run.name}: layer override")
        obs_views = sorted({s["dtype"] for s in sample["bound_views"]})
        scales = sorted({(s["k_scale"], s["v_scale"]) for s in sample["layers"].values()})
        calc = estimate(config, tp=2, context=4096, block=16, inflight=2048,
                        pool_blocks=sample["pool_blocks"],
                        kv_dtype="bfloat16" if dtype == "bfloat16" else "fp8_e4m3_per_tensor")
        check(calc["pool_bytes_per_rank"] == sample["unique_storage_bytes"] == sample["planned_tensor_bytes"],
              f"{run.name} rank {rank}: allocated bytes differ from estimate")
        check(calc["token_capacity_from_pool"] == capacity, f"{run.name}: admission estimate mismatch")
        ranks.append({"rank": rank, "layers": len(sample["layers"]), "cache_view_dtypes": obs_views,
                      "per_layer_k_v_scales": scales, "pool_blocks": sample["pool_blocks"],
                      "pool_bytes": sample["unique_storage_bytes"],
                      "payload_bytes_4096": calc["payload_bytes_per_rank"],
                      "admission_bytes_4096": calc["admission_bytes_per_rank"]})
    return (digest,layout), {"ranks": ranks, "engine_token_capacity": capacity,
            "cases": manifest["cases"], "formal_requests": len(records)-1, "prompt_sha256": digest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--model-config", type=Path, default=Path(__file__).resolve().parents[2] /
                        "configs/models/gemma-4-26B-A4B-it/config.json")
    args = parser.parse_args()
    config = read(args.model_config)
    workload, baseline = arm_summary(args.run / "bf16", "bfloat16", config)
    other, candidate = arm_summary(args.run / "fp8", "fp8_e4m3", config)
    check(workload == other, "Arms used different requests")
    print(json.dumps({"bf16": baseline, "fp8": candidate}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
