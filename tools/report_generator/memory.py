"""Extract the engine's per-worker post-capture memory accounting."""
import argparse
import hashlib
import json
import re
from pathlib import Path

ACCOUNTING = re.compile(
    r"Free memory on device \(([\d.]+)/([\d.]+) GiB\) on startup.*?"
    r"Actual usage is ([\d.]+) GiB for consumed memory \(weights \+ non-torch\), "
    r"([\d.]+) GiB for peak activation, and ([\d.]+) GiB for CUDAGraph memory.*?"
    r"Current kv cache memory in use is ([\d.]+) GiB\.")
FIELDS = ("free_on_start_gib","device_capacity_gib","weights_and_non_torch_gib",
          "peak_activation_gib","graph_gib","profiled_kv_budget_gib")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stdout",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    raw=args.stdout.read_bytes()
    rows=[]
    for i,line in enumerate(raw.decode(errors="replace").splitlines(),1):
        match=ACCOUNTING.search(line)
        if match:
            worker=re.search(r"\((Worker[^ ]*) pid=",line)
            rows.append({"source_line":i,"worker":worker[1] if worker else None,
                         **dict(zip(FIELDS,map(float,match.groups()))),"text":match[0]})
    if not rows: raise SystemExit("No per-worker capture accounting in this log")
    args.output.write_text(json.dumps({"source_sha256":hashlib.sha256(raw).hexdigest(),"rows":rows},indent=2)+"\n")


if __name__=="__main__": main()
