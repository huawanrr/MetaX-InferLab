"""Pair TP4 and Mooncake waves by fixture and recompute their deployment metrics."""
import argparse
import json
from pathlib import Path

from sweep import summarize


def load(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    waves = [json.loads(line) for line in (folder / "waves.jsonl").read_text(encoding="utf-8").splitlines()]
    index = {(w["case"], w["phase"], w["repeat"]): w for w in waves}
    expected = {(name, "warmup" if n == 0 else "measured", n)
                for name in manifest["cases"] for n in range(manifest["repeats"] + 1)}
    if len(index) != len(waves) or index.keys() != expected or any(not w["accepted"] for w in waves):
        raise ValueError(f"{folder}: missing, duplicate or unaccepted waves")
    return manifest, index, summarize(waves)


def compare(root):
    tp, left, a = load(root / "tp4" / "workload")
    pd, right, b = load(root / "pd" / "workload")
    for key in ("model", "max_model_len", "cases", "repeats", "vocabulary_sha256", "input_generation"):
        if tp[key] != pd[key]:
            raise ValueError(f"Deployment manifests differ at {key}")
    for key, wave in left.items():
        hashes = [r["prompt_sha256"] for r in wave["requests"]]
        if hashes != [r["prompt_sha256"] for r in right[key]["requests"]]:
            raise ValueError(f"Token input mismatch at {key}")
    result = {}
    for case in tp["cases"]:
        result[case] = {"tp4": a[case], "pd": b[case],
                        "pd_over_tp4_output_rate": b[case]["output_tokens_s_wave_median"] /
                        a[case]["output_tokens_s_wave_median"],
                        "pd_minus_tp4_ttft_p50_ms": b[case]["ttft_ms"]["p50"] - a[case]["ttft_ms"]["p50"],
                        "pd_minus_tp4_tpot_p50_ms": b[case]["tpot_ms"]["p50"] - a[case]["tpot_ms"]["p50"]}
    return {"model": tp["model"], "max_model_len": tp["max_model_len"],
            "paired_formal_requests": sum(s["requests"] for s in a.values()), "cases": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    encoded = json.dumps(compare(args.root), indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf-8") as file:
            file.write(encoded + "\n")
    else:
        print(encoded)
