"""Keep per-replica token counts for each measured window, including warmups."""
import argparse
import hashlib
import json
import re
from pathlib import Path

NAMES = ("vllm:request_success_total", "vllm:generation_tokens_total", "vllm:prompt_tokens_total",
         "vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total", "vllm:prompt_tokens_by_source_total")


def read(path):
    gauges = {}
    for line in path.read_text().splitlines():
        if not line.startswith(tuple(n+"{" for n in NAMES)):
            continue
        series, count = line.rsplit(" ",1)
        name, labels = series.split("{",1)
        match = re.search(r'(?:^|,)engine="([^"]+)"',labels)
        if match:
            gauges[series] = (name,match[1],float(count))
    return gauges


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    results=[]
    for before in sorted((args.run/"bench").glob("*.before.prom")):
        after=before.with_name(before.name.replace(".before.prom",".after.prom"))
        start=read(before)
        end=read(after)
        engines={}
        for series,(name,rank,value) in end.items():
            delta=value-start.get(series,(None,None,0))[2]
            if delta<0: raise ValueError("Counter reset: "+series)
            fields=engines.setdefault(rank,{})
            key=name.removeprefix("vllm:").removesuffix("_total")
            if key=="prompt_tokens_by_source":
                key+="/"+re.search(r'source="([^"]+)"',series)[1]
            fields[key]=fields.get(key,0)+delta
        results.append({"workload":before.name.split(".")[0],"before_sha256":hashlib.sha256(before.read_bytes()).hexdigest(),
                        "after_sha256":hashlib.sha256(after.read_bytes()).hexdigest(),"engines":engines})
    if not results: raise SystemExit("Missing paired Prometheus data")
    args.out.write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    main()
