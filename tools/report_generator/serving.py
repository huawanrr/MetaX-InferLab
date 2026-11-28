"""Rebuild the serving comparison from each run's vLLM JSON files."""
import argparse
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
METRICS = ("output_throughput", "p50_ttft_ms", "p99_ttft_ms", "p50_tpot_ms", "p99_itl_ms")
NAME = re.compile(r"i(\d+)_o(\d+)_c(\d+)_r(\d+)\.json")


def collect(directory):
    rows = []
    for run in sorted(directory.iterdir()):
        if not (run/"bench").is_dir():
            continue
        groups = defaultdict(list)
        for file in sorted((run/"bench").glob("*.json")):
            match = NAME.fullmatch(file.name)
            if match is None:
                continue
            n_in, n_out, concurrency, repeat = map(int, match.groups())
            data = json.loads(file.read_text(encoding="utf-8"))
            count = data["completed"]
            if count != data["num_prompts"] or data["failed"] != 0:
                raise ValueError(f"Incomplete requests: {file}")
            if data["input_lens"] != [n_in]*count or data["output_lens"] != [n_out]*count:
                raise ValueError(f"Token counts differ from workload: {file}")
            if data["max_concurrency"] != concurrency:
                raise ValueError(f"Concurrency mismatch: {file}")
            groups[n_in, n_out, concurrency].append((repeat,data))
        for (n_in,n_out,concurrency), samples in sorted(groups.items()):
            if sorted(r for r,_ in samples) != [1,2,3]:
                raise ValueError(f"Incomplete repetitions: {run.name}/{n_in}/{n_out}/{concurrency}")
            row = {"run":run.name,"input_tokens":n_in,"output_tokens":n_out,"concurrency":concurrency,
                   "rounds":len(samples),"completed":sum(data["completed"] for _,data in samples)}
            for key in METRICS:
                row[key] = round(statistics.median(data[key] for _,data in samples),4)
            rows.append(row)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,nargs="+",default=[ROOT/"results/raw/baselines",ROOT/"results/raw/parallel"])
    p.add_argument("--output",type=Path,default=ROOT/"results/processed/serving.csv")
    args=p.parse_args()
    rows=[row for d in args.raw for row in collect(d)]
    if not rows: raise SystemExit("No complete serving runs found")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("w",newline="",encoding="utf-8") as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} workload/configuration pairs; {sum(x['completed'] for x in rows)} completed requests")


if __name__=="__main__":
    main()
