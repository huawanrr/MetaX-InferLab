"""Independently count actual compiled warp values from public per-launch worker JSONL records."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def audit(root):
    pair = json.loads((root / "long-quality-scalar-comparison.json").read_bytes())
    modules = json.loads((root / "modules/manifest.json").read_bytes())["modules"]
    expected_shapes = {(2048, k, d) for k in (2048, 4096) for d in (256,512)}
    invariants, per_rank, totals = {}, [], {}
    for role, label in (("baseline","blockm32_q2048"), ("warps8_q2048","warps8_q2048")):
        total = Counter()
        expected_paths = set()
        for doc in pair["documents"]:
            tag = doc["request_ids"][label]
            workers = sorted(doc["observer_ranks"][label],key=lambda r:r["rank"])
            assert [w["rank"] for w in workers] == [0,1,2,3]
            for end in workers:
                rank = end["rank"]
                file = root / role / "quality-trace" / tag / f"rank-{rank}.jsonl"
                expected_paths.add(file)
                events = [json.loads(line) for line in file.read_bytes().splitlines()]
                assert all((r["tag"],r["rank"],r["pid"],r["source_sha256"]) == (tag,rank,end["pid"],modules[role]) for r in events)
                assert events[0]["kind"] == "begin" and events[-1]["kind"] == "end"
                assert {k:v for k,v in events[-1].items() if k != "kind"} == end
                full_layers = set(events[0]["layers"])
                assert len(full_layers) == 60
                groups = defaultdict(dict)
                for number, row in enumerate(events[1:-1],1):
                    shape = (row["max_q"],row["max_k"],row["head_dim"])
                    assert row["kind"] == "call" and row["call"] == number and shape in expected_shapes
                    assert row["layer"] in full_layers and len(row["launches"]) == 1
                    assert row["layer"] not in groups[shape] and "error" not in row
                    launch = row["launches"][0]
                    expected_warps = 8 if (role=="warps8_q2048" and shape[-1]==512) else 4
                    assert launch["compiled"]["num_warps"] == expected_warps and launch["compiled_hash"]
                    assert "PV_ACCUMULATE" not in launch["kwargs"]
                    if expected_warps == 8:
                        assert launch["kwargs"]["num_warps"] == 8
                    groups[shape][row["layer"]] = launch
                    total[(shape[-1],expected_warps)] += 1
                assert len(events) == 122 and set(groups) == expected_shapes
                for group in end["summary"]["groups"]:
                    shape = group["max_q"],group["max_k"],group["head_dim"]
                    entries = groups[shape]
                    assert len(entries) == (10 if shape[-1] == 512 else 50)
                    assert set(entries) == set(group["layers"]) and len(entries) == group["calls"] == group["launches"]
                    hist = Counter(str(x["compiled"]["num_warps"]) for x in entries.values())
                    assert hist == group["compiled_num_warps"] and group["errors"] == 0
                    assert set(x["compiled_hash"] for x in entries.values()) == set(group["compiled_hashes"])
                assert len(end["summary"]["groups"]) == 4
                for k in (2048,4096):
                    gl = set(groups[(2048,k,512)])
                    wl = set(groups[(2048,k,256)])
                    assert not (gl & wl) and gl | wl == full_layers
                for shape, entries in groups.items():
                    key = (doc["sample"],rank,shape)
                    if role == "baseline":
                        invariants[key] = entries
                    else:
                        control = invariants[key]
                        assert set(control) == set(entries)
                        for layer, trial in entries.items():
                            original = control[layer]
                            assert original["grid"] == trial["grid"]
                            base = dict(original["kwargs"])
                            if shape[-1] == 512:
                                assert "num_warps" not in base
                                base["num_warps"] = 8
                            assert trial["kwargs"] == base
                per_rank.append({"arm":label,"sample":doc["sample"],"rank":rank,"pid":end["pid"],
                                 "target_launches":20,"window_launches":100})
        assert expected_paths == set((root/role/"quality-trace").glob("*/*.jsonl"))
        totals[label] = {f"head_dim_{d}_compiled_warps_{w}":n for (d,w),n in sorted(total.items())}
    return {"scope":"Host-side launch observation during the four dedicated natural-text requests. "
                    "Warp values come from the actual returned Triton compiled metadata per launch. Timed performance requests carry no such trace.",
            "per_arm":totals,"observed_rank_files":len(per_rank),"rows":per_rank}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--output",type=Path)
    args = cli.parse_args()
    content = json.dumps(audit(args.root),indent=2)+"\n"
    if args.output:
        with args.output.open("x",encoding="utf-8",newline="\n") as out: out.write(content)
    else:
        print(content,end="")
