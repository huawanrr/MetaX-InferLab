"""Measure four separately launched 31B TP2 services with identical C1 inputs and replay their SSE."""
import argparse
from datetime import datetime
import gzip
from itertools import combinations
import json
import math
from pathlib import Path
import re
from statistics import mean, median
import sys
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "kernels/attention_prefill"))
import serving_compare as serving


PAIRS = ("01", "03", "21", "23")
LENGTHS = (512, 8192)
REPEATS = range(4)  # 0 is warmup
FIELDS = ("ttft_ms", "tpot_ms", "wall_ms", "output_tokens_per_s")


def pair_name(value):
    pair = value.replace(",", "")
    if pair not in PAIRS:
        raise argparse.ArgumentTypeError("Expected one directed pair: 01, 03, 21, 23")
    return pair


def load(path):
    return json.loads(path.read_bytes())


def run(args):
    args.base = args.base_url.rstrip("/")
    args.out.mkdir(parents=True, exist_ok=False)
    try:
        with urlopen(args.base + "/v1/models", timeout=20) as response:
            models = json.load(response)
        serving.save(args.out / "models.json", models)
        matches = [entry for entry in models["data"] if entry["id"] == serving.MODEL]
        if len(matches) != 1 or matches[0]["max_model_len"] < max(LENGTHS) + serving.OUTPUT:
            raise ValueError("Expected one gemma-4-31B-it endpoint with capacity for 8192 + 128 tokens")
        payload = {"model":serving.MODEL, "prompt":serving.CORPUS, "add_special_tokens":False}
        with serving.post(args.base + "/tokenize", payload, 30) as response:
            vocabulary = json.load(response)["tokens"]
        if not vocabulary or any(type(token) is not int or not 0 <= token < 2**32 for token in vocabulary):
            raise ValueError("Invalid fixture vocabulary")
        workload = {"model":serving.MODEL, "context":matches[0]["max_model_len"], "input_lengths":LENGTHS,
                    "output_tokens":serving.OUTPUT, "concurrency":1, "temperature":0, "seed":678,
                    "vocab":vocabulary, "vocab_sha256":serving.ids_hash(vocabulary), "started_utc":serving.utc(),
                    "pair":args.pair, "run_id":args.run_id, "socket_timeout_s":args.timeout}
        serving.save(args.out / "workload.json", workload)
        for length in LENGTHS:
            for repeat in REPEATS:
                serving.wave(args, vocabulary, length, repeat)
        serving.save(args.out / "completed.json", {"completed_utc":serving.utc(), "requests":8})
    except Exception as error:
        serving.save(args.out / "error.json", {"utc":serving.utc(), "error":f"{type(error).__name__}: {error}"})
        raise


def source_counters(path):
    counts = {}
    for line in gzip.decompress(path.read_bytes()).decode().splitlines():
        if not line.startswith("vllm:prompt_tokens_by_source_total{"):
            continue
        labels, value = line.rsplit("}", 1)
        tags = dict(re.findall(r'(\w+)="([^"]*)"', labels))
        key = tags.get("source")
        if (tags.get("model_name") != serving.MODEL or tags.get("engine") != "0"
                or key not in serving.SOURCES or key in counts):
            raise ValueError(f"Unexpected or duplicated prompt-source series in {path}")
        number = float(value)
        if not math.isfinite(number) or not number.is_integer() or number < 0:
            raise ValueError(f"Invalid prompt-source counter in {path}")
        counts[key] = int(number)
    if set(counts) != set(serving.SOURCES):
        raise ValueError(f"Incomplete prompt-source counters in {path}")
    return counts


def read_trial(directory, length, repeat, vocabulary):
    row, body = serving.read_wave(directory, length, repeat, vocabulary)
    path = directory / f"i{length}-r{repeat}"
    before, after = [source_counters(path / f"{tag}.prom.gz") for tag in ("before","after")]
    if {k:after[k]-before[k] for k in before} != row["prompt_source_deltas"]:
        raise ValueError(f"Raw Prometheus snapshots disagree with the stored counters at {path}")
    arrivals = load(path / "line-arrivals-ms.json")
    if (not arrivals or any(not math.isfinite(ms) or ms < 0 for ms in arrivals)
            or arrivals != sorted(arrivals) or row["wall_ms"] < arrivals[-1]
            or not math.isclose(row["output_tokens_per_s"], 1000 * serving.OUTPUT / row["wall_ms"])):
        raise ValueError(f"Inconsistent line-arrival timestamps or wall time at {path}")
    return row, body


def compare(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    arms, workloads = {}, []
    previous_end = None
    for pair, directory in zip(PAIRS, args.arms, strict=True):
        w = load(directory / "workload.json")
        end = load(directory / "completed.json")
        if w["pair"] != pair or w["run_id"] != args.run_id or end["requests"] != 8 or (directory/"error.json").exists():
            raise ValueError(f"Wrong pair/run or incomplete evidence at {directory}")
        start, stop = map(datetime.fromisoformat, (w["started_utc"], end["completed_utc"]))
        if stop < start or (previous_end is not None and start < previous_end):
            raise ValueError("The four completed clients must follow the fixed 01,03,21,23 sequence")
        previous_end = stop
        controls = {k:w[k] for k in ("model","context","input_lengths","output_tokens","concurrency","temperature",
                                      "seed","vocab","vocab_sha256","socket_timeout_s")}
        if workloads and controls != workloads[0]:
            raise ValueError("Client settings or tokenization differ between pairs")
        if (w["model"],w["input_lengths"],w["output_tokens"],w["concurrency"],w["temperature"],w["seed"]) != (
                serving.MODEL,list(LENGTHS),serving.OUTPUT,1,0,678) or serving.ids_hash(w["vocab"]) != w["vocab_sha256"]:
            raise ValueError("Unexpected workload settings")
        workloads.append(controls)
        arms[pair] = directory
    trials, summaries, salts, response_ids = [], {}, set(), set()
    for length in LENGTHS:
        measured = {field:{pair:[] for pair in PAIRS} for field in FIELDS}
        for repeat in REPEATS:
            rows, normalized_bodies = {}, []
            for pair, directory in arms.items():
                row, body = read_trial(directory, length, repeat, workloads[0]["vocab"])
                if row["cache_salt"] in salts or row["response_id"] in response_ids:
                    raise ValueError(f"Reused cache salt or response ID at {pair}/{length}/{repeat}")
                salts.add(row["cache_salt"])
                response_ids.add(row["response_id"])
                normalized_bodies.append(body)
                rows[pair] = row
                if repeat:
                    for field in FIELDS:
                        measured[field][pair].append(row[field])
            if any(body != normalized_bodies[0] for body in normalized_bodies[1:]):
                raise ValueError(f"Requests differ across pairs at {length}/{repeat}")
            outputs = []
            for left, right in combinations(PAIRS,2):
                a, b = rows[left], rows[right]
                first = next((i for i,(x,y) in enumerate(zip(a["token_ids"],b["token_ids"],strict=True)) if x != y), None)
                outputs.append({"pairs":[left,right], "ids_equal":first is None, "first_different_index":first,
                                "text_equal":a["text"] == b["text"]})
            trials.append({"inputs":length,"repeat":repeat,"phase":"measured" if repeat else "warmup",
                           "input_ids_sha256":rows["01"]["prompt_ids_sha256"],"output_comparisons":outputs,
                           "by_pair":{pair:{k:row[k] for k in (*FIELDS,"response_id","output_ids_sha256","text_sha256",
                                                       "prompt_source_deltas","finish_reason")} for pair,row in rows.items()}})
        shape = {}
        for field, per_pair in measured.items():
            # A client cannot resolve per-token spacing when an SSE chunk combines multiple tokens.
            medians = {p:median(xs) if None not in xs else None for p,xs in per_pair.items()}
            result = {"three_formal_values":per_pair,"pair_medians":medians}
            if None not in medians.values():
                node = mean([medians["01"],medians["23"]])
                system = mean([medians["03"],medians["21"]])
                contrasts = [mean([per_pair["03"][i],per_pair["21"][i]]) - mean([per_pair["01"][i],per_pair["23"][i]])
                             for i in range(3)]
                result.update(node_mean_of_pair_medians=node, sys_mean_of_pair_medians=system,
                              sys_minus_node_pct=(100*(system/node-1) if node else None),
                              per_repeat_sys_minus_node=contrasts, median_paired_sys_minus_node=median(contrasts))
            shape[field] = result
        summaries[str(length)] = shape
    serving.save(args.out, {"run_id":args.run_id,"pair_order":PAIRS,"node_pairs":["01","23"],"sys_pairs":["03","21"],
                           "trials":trials,"summary":summaries,"all_outputs_exact":all(p["ids_equal"] and p["text_equal"]
                              for t in trials for p in t["output_comparisons"]),
                           "scope":"One ordered start per physical pair; same request inputs in three formal repetitions. "
                                   "NODE/SYS compares these four deployments under the recorded host policy. "
                                   "TTFT and singleton TPOT replay from SSE arrivals; wall is sampled immediately after DONE."})


if __name__ == "__main__":
    compare_mode = sys.argv[1:2] == ["compare"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Fresh client directory or new comparison JSON")
    parser.add_argument("--run-id", required=True, help="One experiment ID shared by all four pair launches")
    if compare_mode:
        parser.add_argument("--arms",required=True,type=Path,nargs=4,metavar=("PAIR01","PAIR03","PAIR21","PAIR23"))
    else:
        parser.add_argument("--base-url",required=True)
        parser.add_argument("--pair",required=True,type=pair_name)
        parser.add_argument("--timeout",type=int,default=600)
    args = parser.parse_args(sys.argv[2:] if compare_mode or sys.argv[1:2] == ["run"] else sys.argv[1:])
    if not args.run_id.strip() or (not compare_mode and args.timeout <= 0):
        parser.error("Provide a nonempty run ID and positive request timeout")
    (compare if compare_mode else run)(args)
