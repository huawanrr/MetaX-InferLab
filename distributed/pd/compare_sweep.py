"""Pair TP4 and Mooncake waves by fixture and recompute their deployment metrics."""
import argparse
import json
from pathlib import Path

from sweep import summarize


def read(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    waves = [json.loads(line) for line in (folder / "waves.jsonl").read_text(encoding="utf-8").splitlines()]
    index = {(w["case"], w["phase"], w["repeat"]): w for w in waves}
    if len(index) != len(waves):
        raise ValueError(f"{folder}: duplicate waves")
    return manifest, index


def validate(manifest, index, label):
    expected = {(name, "warmup" if n == 0 else "measured", n)
                for name in manifest["cases"] for n in range(manifest["repeats"] + 1)}
    if index.keys() != expected or any(not w["accepted"] for w in index.values()):
        raise ValueError(f"{label}: missing, extra or unaccepted waves")


def compare(root, pd_retry=None):
    tp, left = read(root / "tp4" / "workload")
    pd, right = read(root / "pd" / "workload")
    fixed = ("model", "max_model_len", "repeats", "vocabulary_sha256", "input_generation", "round_design")
    for key in (*fixed, "cases"):
        if tp[key] != pd[key]:
            raise ValueError(f"Deployment manifests differ at {key}")
    validate(tp, left, "TP4")
    sources = {name: "initial" for name in pd["cases"]}
    excluded = []
    if pd_retry:
        retry, replacement = read(pd_retry)
        if any(retry[k] != pd[k] for k in fixed) or not set(retry["cases"]).issubset(pd["cases"]):
            raise ValueError("Retry must repeat fixed fixtures from the original deployment")
        validate(retry, replacement, "PD retry")
        for name in retry["cases"]:
            original = [(key, w) for key, w in right.items() if w["case"] == name]
            if len(original) == pd["repeats"] + 1 and all(w["accepted"] for _, w in original):
                raise ValueError(f"Refusing to replace an already accepted case: {name}")
            sources[name] = "retry"
            for key, wave in original:
                excluded.append({"case":name, "phase":wave["phase"], "repeat":wave["repeat"],
                                 "accepted":wave["accepted"]})
                del right[key]
        right.update(replacement)
    validate(pd, right, "paired PD samples")
    a, b = summarize(left.values()), summarize(right.values())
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
            "pd_source_per_case": sources, "excluded_initial_pd_waves": excluded,
            "paired_formal_requests": sum(s["requests"] for s in a.values()), "cases": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pd-retry", type=Path, help="workload directory of a full identical-shape PD retry")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    encoded = json.dumps(compare(args.root, args.pd_retry), indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf-8") as file:
            file.write(encoded + "\n")
    else:
        print(encoded)
