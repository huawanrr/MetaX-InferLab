"""Recompute three-way matched scores and check the observed installed scales."""
import argparse
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from calibrate import derive

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "corpus"))
from compare import compare, read


def load_trace(directory):
    scores = read(directory / "scores.json")
    events = [json.loads(s) for s in (directory / "chunks.jsonl").read_text().splitlines()]
    for sample in scores["samples"]:
        rows = [r for r in events if r["request"] == sample["request"]]
        if ([[r["start"], r["end"]] for r in rows] != sample["chunks"] or
                any(r["preemptions"] or r["prompt_tokens"] != 256 for r in rows)):
            raise ValueError("Unexpected scheduler trace")
    calibration = read(directory / "calibration-input.json")
    tagged = [r for r in events if r["request"] == calibration["request"]]
    if calibration["chunks"] != [[r["start"], r["end"]] for r in tagged] or len(events) != 68:
        raise ValueError("Calibration or scoring trace is incomplete")
    return scores


def verify_scales(directory, arm, expected):
    spans = {}
    for rank in range(2):
        observed = read(directory / f"layers-rank{rank}.json")["layers"]
        if set(observed) != set(expected):
            raise ValueError("Unexpected layer names")
        rows = [json.loads(s) for s in (directory / f"calibration-rank{rank}.jsonl").read_text().splitlines()]
        for name, values in observed.items():
            selected = [r for r in rows if r["layer"] == name]
            if len(selected) != 4 or any(r["tokens"] != 64 for r in selected):
                raise ValueError(f"{arm}/{name}: invalid write capture")
            for k in ("k","v"):
                ref = expected[name][k] if arm == "calibrated" else 1.0
                if not math.isclose(ref, values[k + "_scale"], rel_tol=1e-7):
                    raise ValueError(f"{arm}/{name}: scalar buffer differs from requested scale")
                if arm == "tokenhead":
                    for row in selected:
                        matrix = row[k + "_written_scales"]
                        if len(matrix) != 64 or row[k + "_scale_error_max"] > 1e-5:
                            raise ValueError("Scale read from a live slot disagrees with absmax/448")
                        vals = [v for head in matrix for v in head]
                        bounds = spans.setdefault(k, [float("inf"), 0.0])
                        bounds[:] = [min(bounds[0], min(vals)), max(bounds[1], max(vals))]
    return spans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--earlier",type=Path,required=True)
    args=parser.parse_args()
    source=read(args.run/"static-scales.json")
    with TemporaryDirectory() as temp:
        path = Path(temp) / "replayed-scales.json"
        derive(SimpleNamespace(out=args.run / "bf16", scales=path))
        if read(path) != source:
            raise ValueError("Frozen scales differ from the BF16 calibration observations")
    baseline=load_trace(args.run/"bf16")
    unit=load_trace(args.run/"unit")
    cal=read(args.run/"bf16/calibration-input.json")
    results={}
    for arm in ("bf16","unit","calibrated","tokenhead"):
        sub=args.run/arm
        if read(sub/"calibration-input.json")!=cal:
            raise ValueError("Calibration input differs")
        bounds=verify_scales(sub,arm,source["scales"])
        if arm=="bf16":
            continue
        candidate=load_trace(sub)
        metrics=compare(baseline,candidate)
        unit_scores=[x for row in unit["samples"] for x in row["gold_logprobs"]]
        new_scores=[x for row in candidate["samples"] for x in row["gold_logprobs"]]
        metrics["mean_abs_change_vs_unit_fp8"]=math.fsum(abs(x-y) for x,y in zip(unit_scores,new_scores,strict=True))/len(unit_scores)
        if bounds:
            metrics["dynamic_written_scale_range"]=bounds
        results[arm]=metrics
    for arm,new,old in [("bf16",baseline,"bf16"),("unit",unit,"fp8")]:
        prev=read(args.earlier/old/"scores.json")
        if old == "fp8":
            compare(baseline, prev)
        else:
            compare(prev, unit)
        delta=[abs(x-y) for a,b in zip(new["samples"],prev["samples"],strict=True) for x,y in zip(a["gold_logprobs"],b["gold_logprobs"],strict=True)]
        results[arm+"_control_replay"]={"same_tokens":len(delta),"max_abs_logprob_change":max(delta),"changed_tokens":sum(v!=0 for v in delta)}
    print(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
