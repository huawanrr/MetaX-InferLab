"""Send one disjoint calibration prompt and derive frozen per-layer FP8 scales."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from urllib.request import Request, urlopen

TAG = "wikitext2-ca1bca1bca1b-99"
PASSAGE = (
    "A field crew ran a small weather station on a hill. At 08:15 the west sensor reported "
    "12.7 degrees, while the east sensor read 11.9. The logbook recorded two actions: replace "
    "the loose cable and check the reading after sunset. A second team labelled the samples "
    "A104, B267 and C385 before returning them to the laboratory. Which observations could "
    "another crew reproduce from the recorded conditions? Reply in one plain sentence. "
)


def write(path, item):
    with path.open("x", encoding="utf-8") as f:
        json.dump(item, f, indent=2)
        f.write("\n")


def post(url, route, payload):
    req = Request(url + route, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urlopen(req, timeout=180) as response:
        return json.load(response)


def prompt(args):
    tokens = post(args.url,"/tokenize",{"model":args.model,"prompt":PASSAGE * 6,"add_special_tokens":False})["tokens"][:256]
    if len(tokens)!=256:
        raise ValueError("Expected a 256-token calibration prompt")
    payload={"model":args.model,"prompt":tokens,"request_id":TAG,"temperature":0,"max_tokens":1,
             "seed":1751,"prompt_logprobs":1,"return_token_ids":True,"add_special_tokens":False}
    row=post(args.url,"/v1/completions",payload)
    if row["choices"][0]["prompt_token_ids"]!=tokens or row["usage"]["completion_tokens"]!=1:
        raise ValueError("Calibration request token mismatch")
    chunks=[json.loads(x) for x in (args.out/"chunks.jsonl").read_text().splitlines()]
    spans=[[x["start"],x["end"]] for x in chunks if x["request"]==TAG]
    if spans!=[[0,64],[64,128],[128,192],[192,256]]:
        raise ValueError(f"Unexpected calibration request chunks: {spans}")
    write(args.out/"calibration-input.json",{"request":TAG,"token_count":len(tokens),"chunks":spans,
          "token_ids":tokens,"token_sha256":hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
          "use":"one synthetic prompt before WikiText evaluation; excluded from scoring"})


def derive(args):
    maxima={}
    for rank in range(2):
        rows=[json.loads(s) for s in (args.out/f"calibration-rank{rank}.jsonl").read_text().splitlines()]
        grouped={}
        for row in rows:
            grouped.setdefault(row["layer"],[]).append(row)
        if len(grouped)!=30 or any([r["tokens"] for r in group]!=[64]*4 for group in grouped.values()):
            raise ValueError("Every layer must observe all four calibration chunks")
        for layer,group in grouped.items():
            entry=maxima.setdefault(layer,{"k":0,"v":0})
            for label in ("k","v"):
                peak=max(r[label+"_absmax"] for r in group)
                if not math.isfinite(peak) or peak<=0:
                    raise ValueError("Invalid calibration maximum")
                entry[label]=max(entry[label],peak)
    scales={name:{k:max(v/448,1e-6) for k,v in peaks.items()} for name,peaks in maxima.items()}
    write(args.scales,{"method":"max(abs(x)) over calibration tokens, local KV heads and both TP ranks; divide by E4M3FN max 448; minimum 1e-6","source":"bf16","absmax":maxima,"scales":scales})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="action",required=True)
    a=subs.add_parser("prompt")
    a.add_argument("--url",required=True); a.add_argument("--model",required=True)
    a.add_argument("--out",type=Path,required=True)
    b=subs.add_parser("derive")
    b.add_argument("--out",type=Path,required=True); b.add_argument("--scales",type=Path,required=True)
    args=parser.parse_args()
    (prompt if args.action=="prompt" else derive)(args)
