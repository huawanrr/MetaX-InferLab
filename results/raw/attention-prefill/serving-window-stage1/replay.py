"""Replay stage-1 serving observations from original bytes. Python 3.10+, standard library.

Use --private on the complete original package to decode natural-text HTTP. On a
public projection, the same command without --private replays the timed SSE, QA,
launches, metrics and the published scores; those original natural HTTPs stay private.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import re
import runpy
import shlex
from statistics import median


CONTROL = "warps8_q2048"
TRIAL = "window_stage1_q2048"
ARMS = ("baseline", TRIAL)
NAMES = (CONTROL, TRIAL)
HASHES = ("d3e60b5b8fdf9002e5ed6f9cdf08950b5253c5a0ae5083f7174af5a8a2e2063b",
          "26efa2bd6370bf968b51d69b90a5353b4fedd4df426a2b1bcb75308a5221275d")
MODEL = "gemma-4-31B-it"
GIB36 = 38654705664
PARQUET = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
TOKENIZER = "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f"
SAMPLE_FILE = "8ad6db032c283af7a341cfbe6edfa7907c0c1d379a1d9ef8e1a8b3f1440a11a7"
LOCAL = {"local_compute": 4096, "local_cache_hit": 0, "external_kv_transfer": 0}
METRICS = {"ttft_ms": "ttft_ms", "tpot_ms": "tpot_ms", "wall_ms": "wall_ms",
           "output_tokens_per_s": "output_tokens_s", "done_arrival_ms": "done_arrival_ms"}


def require(test, label):
    if not test:
        raise ValueError(label)


def load(p):
    return json.loads(p.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def setup(repo):
    here = repo / "results/raw/attention-prefill"
    return (runpy.run_path(str(here / "serving-warps8-q2048/independent_replay.py")),
            runpy.run_path(str(here / "serving-pvacc-q2048/independent-quality/audit.py")),
            runpy.run_path(str(here / "serving-warps8-q2048/check_wikitext_scalars.py"))["check"])


def perf(root, sse):
    original = load(root / "performance-compare.json")
    vocabularies = [load(root / role / "perf/workload.json") for role in ARMS]
    vocab = vocabularies[0]["vocab"]
    require(all(x["vocab"] == vocab and x["vocab_sha256"] == sse["ids_hash"](vocab)
                and x["baseline_variant"] == CONTROL and x["model"] == MODEL and x["profile"] is False
                and x["concurrency"] == 1 and x["output_tokens"] == 128 for x in vocabularies), "Workload identity")
    require(len(original["pairs"]) == 8, "Expected eight paired observations")
    rows, summaries, salts, response_ids = [], {}, set(), set()
    for n in (8192, 32768):
        pairs = []
        for repeat in range(4):
            phase = "measured" if repeat else "warmup"
            rng = random.Random(f"inferlab-pd-v1/{n}:128:1/{phase}/{repeat}/0")
            expected = {"model": MODEL, "max_tokens": 128, "temperature": 0, "seed": 678,
                        "ignore_eos": True, "add_special_tokens": False, "return_token_ids": True,
                        "stream": True, "stream_options": {"include_usage": True}, "prompt": rng.choices(vocab, k=n)}
            items = [sse["stream"](root / arm / "perf" / f"i{n}-r{repeat}") for arm in ARMS]
            for sample, request, _ in items:
                salt = request.pop("cache_salt")
                require(re.fullmatch("[0-9a-f]{32}", salt) and salt not in salts and sample["id"] not in response_ids
                        and request == expected and sample["prompt_echo_present"], "Repeated salt/ID or wrong request")
                salts.add(salt)
                response_ids.add(sample["id"])
            (left, _, xs), (right, _, ys) = items
            first = next((i for i, (x, y) in enumerate(zip(xs, ys, strict=True)) if x != y), None)
            matching = sum(x == y for x, y in zip(xs, ys, strict=True))
            text_equal = left["response_text_sha256"] == right["response_text_sha256"]
            row = {"input": n, "repeat": repeat, "phase": phase, "arms": dict(zip(NAMES, (left, right))),
                   "matching_output_positions": matching, "first_different_index": first, "text_equal": text_equal}
            matched = [r for r in original["pairs"] if r["inputs"] == n and r["repeat"] == repeat]
            require(len(matched) == 1, "Missing paired onsite result")
            field = matched[0]
            require(field["phase"] == phase and field["ids_equal"] == (first is None)
                    and field["text_equal"] == text_equal and field["first_different_index"] == first, "Output pairing")
            for label, key in METRICS.items():
                if label != "done_arrival_ms":
                    require([field[label][v] for v in NAMES] == [left[key], right[key]], f"{label} disagrees with onsite")
            rows.append(row)
            if repeat:
                pairs.append(row["arms"])
        out = {}
        for label, key in METRICS.items():
            vals = [[p[role][key] for p in pairs] for role in NAMES]
            if any(v is None for vs in vals for v in vs):
                require(label == "tpot_ms" and label not in original["measured_medians"][str(n)], "Unexpected absent metric")
                continue
            med = list(map(median, vals))
            shift = median(y - x for x, y in zip(*vals, strict=True))
            rel = med[1] / med[0] - 1
            out[label] = {**dict(zip(NAMES, med)), "candidate_minus_control": shift, "relative_change_of_medians": rel}
            if label != "done_arrival_ms":
                require(out[label] == original["measured_medians"][str(n)][label], f"{n} {label} median differs")
        summaries[str(n)] = out
    return {"pairs": rows, "formal_pairs": 6, "warmup_pairs": 2, "measured_medians": summaries,
            "total_matching_generated_positions_including_warmup": sum(r["matching_output_positions"] for r in rows),
            "maximum_wall_minus_wire_done_ms": max(s["wall_minus_done_ms"] for row in rows for s in row["arms"].values()),
            "wall_definition": "Monotonic end sampled immediately after [DONE]. The raw line clocks independently reconstruct TTFT, single-token TPOT and [DONE] arrival; wall minus that arrival is retained."}


def cache_snapshot(folder):
    raw = gzip.decompress((folder / "metrics.prom.gz").read_bytes())
    lines = raw.decode().splitlines()
    def sample(prefix):
        candidates = [s for s in lines if s.startswith("vllm:" + prefix + "{")]
        require(len(candidates) == 1 and 'engine="0"' in candidates[0], prefix)
        return candidates[0]
    config = sample("cache_config_info")
    evictions = sample("num_preemptions_total")
    require(f'kv_cache_memory_bytes="{GIB36}"' in config and 'num_gpu_blocks="58982"' in config
            and 'enable_prefix_caching="True"' in config and float(config.split()[-1]) == 1, "Cache pool")
    require(f'model_name="{MODEL}"' in evictions and float(evictions.split()[-1]) == 0, "Unexpected preemption")
    models = (folder / "models.json").read_bytes()
    recorded = load(folder / "check.json")["observation"]
    require([r["id"] for r in json.loads(models)["data"]] == [MODEL] and recorded["metrics_sha256"] == sha(raw)
            and recorded["models_sha256"] == sha(models) and recorded["kv_cache_memory_bytes"] == GIB36
            and recorded["num_gpu_blocks"] == 58982 and recorded["num_preemptions_total"] == 0, "KV receipt")
    return recorded


def environment(root):
    sources = {}
    for line in (root / "source.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        require(name not in sources and sha((root / "source" / name).read_bytes()) == digest, "Frozen source " + name)
        sources[name] = digest
    modules = load(root / "modules/manifest.json")
    require(modules["baseline_variant"] == CONTROL and modules["modules"] == dict(zip(ARMS, HASHES)), "Wrong modules")
    roots = {}
    for role, digest in zip(ARMS, HASHES):
        d = root / role
        require(sha((root / "modules" / role / "triton_unified_attention.py").read_bytes()) == digest, "Module source")
        workers = [load(p) for p in sorted((d / "provenance").glob("rank-*.json"))]
        require([w["rank"] for w in workers] == list(range(4)) and len({w["pid"] for w in workers}) == 4
                and all(w["source_sha256"] == digest and len(set(w["layers"])) == 60 and
                        w["runtime_environment"] == {"VLLM_SERVER_DEV_MODE":"1","PYTHONFAULTHANDLER":"1"}
                        for w in workers), "Four-rank provenance")
        obs = sorted(load(d / "observer-before-performance.json")["results"], key=lambda w: w["rank"])
        require(len(obs) == 4 and all(not seen["active"] and all(seen[k] == w[k] for k in ("rank","pid","source_sha256"))
                                      for seen, w in zip(obs, workers, strict=True)), "Observer attached during timing")
        cmd = (d / "server/command.sh").read_text().splitlines()
        argv = shlex.split(next(x for x in cmd if x.startswith("exec ")))
        require(any(shlex.split(l) == ["export", "CUDA_VISIBLE_DEVICES=0,1,2,3"] for l in cmd)
                and "--enforce-eager" not in argv and "--profiler-config" not in argv, "Backend selection")
        for flag, value in {"--tensor-parallel-size":"4", "--max-num-batched-tokens":"2048","--max-model-len":"33280",
                            "--max-num-seqs":"4","--dtype":"bfloat16","--kv-cache-memory-bytes":str(GIB36),
                            "--served-model-name":MODEL,"--attention-backend":"TRITON_ATTN"}.items():
            require(argv.count(flag) == 1 and argv[argv.index(flag)+1] == value, flag)
        comp = json.loads(argv[argv.index("--compilation-config")+1])
        require(comp["mode"] == 3 and comp["cudagraph_mode"] == "FULL_AND_PIECEWISE"
                and comp["cudagraph_capture_sizes"] == [1,2,4], "Graph launch")
        logs = [(d / "server" / n).read_text(encoding="utf8", errors="replace") for n in ("stdout.log","stderr.log")]
        require(any("Initializing a V1 LLM engine" in l and "FULL_AND_PIECEWISE" in l and "VLLM_COMPILE" in l
                    for l in logs[0].splitlines()) and "Graph capturing finished" in logs[0], "Engine mode")
        for pattern in ("mixed prefill-decode, PIECEWISE", "decode, FULL"):
            require(any(pattern in l and "3/3" in l for l in logs[1].splitlines()), "Missing graph capture")
        release = load(d / "release.json")
        require(release["ok"] and release["released"] and release["samples"][-1]["port_available"]
                and release["samples"][-1]["no_gpu_processes"], "Release")
        utc = {key:(d / (key + ".utc")).read_text().strip()
               for key in ("start","ready","performance-finished","fixed-quality-finished","stopped")}
        times = list(map(datetime.fromisoformat, utc.values()))
        require(times == sorted(times), "Arm timestamps")
        roots[role] = {"module_sha256":digest, "worker_pids":[w["pid"] for w in workers], "utc":utc, "argv":argv,
                       "kv_snapshots":{n:cache_snapshot(d / n) for n in ("kv-before","kv-after")},
                       "release_ok": True}
    order = (root / "arm-order.txt").read_text().splitlines()
    require(set(order) == set(ARMS) and len(order) == 2 and roots[ARMS[0]]["argv"] == roots[ARMS[1]]["argv"], "Arm order or flags")
    require(datetime.fromisoformat(roots[order[0]]["utc"]["stopped"]) <= datetime.fromisoformat(roots[order[1]]["utc"]["start"]),
            "Overlapping GPU lifetimes")
    require(load(root / "performance-compare.json")["arm_order"] == order and
            (root / "execution-mode.txt").read_text().strip() == "compiled" and (root / "candidate.txt").read_text().strip() == TRIAL,
            "Execution identity")
    return {"arm_order":order, "arms":roots, "verified_source_files":len(sources), "source_commit":(root/"source-commit.txt").read_text().strip()}


def launch_records(root, role, doc, wire, stage):
    arm = CONTROL if role == "baseline" else role
    tag = doc["request_ids"][arm]
    d = root / role / "long-quality" / f"doc-{doc['sample']}"
    ticks = [load(p/"http-timing.json")[key] for p in (d/"begin", d, d/"end") for key in ("start_mono_ns","end_mono_ns")]
    require(all(a < b for a,b in zip(ticks,ticks[1:])), "RPC does not bracket natural completion")
    receipts = []
    for action in ("begin","end"):
        req, resp = wire["exchange"](d/action)
        require(req["method"] == "inferlab_quality_trace" and req["kwargs"] == {"action":action,"tag":tag},
                "Wrong observer RPC")
        rr = sorted(resp["results"], key=lambda r:r["rank"])
        require([r["rank"] for r in rr] == list(range(4)) and len({r["pid"] for r in rr}) == 4, "Worker identities")
        receipts.append(rr)
    sig, geometry, binaries, rank_logs = Counter(), Counter(), defaultdict(set), []
    for rank, (b,e) in enumerate(zip(*receipts, strict=True)):
        data = (root/role/"quality-trace"/tag/f"rank-{rank}.jsonl").read_bytes()
        require(data == gzip.decompress((d / f"rank-{rank}.jsonl.gz").read_bytes()), "Original worker/client trace mismatch")
        published = next(r for r in doc["workers"][arm] if r["rank"] == rank)
        require(sha(data) == published["raw_sha256"], "Different onsite raw launch log")
        lines = [json.loads(s) for s in data.splitlines()]
        head, *calls, tail = lines
        fields = ("rank","pid","source_sha256","tag")
        frozen = load(root/role/"provenance"/f"rank-{rank}.json")
        ident = [rank, frozen["pid"], HASHES[ARMS.index(role)], tag]
        require(all([x[k] for k in fields] == ident for x in [b,e,*lines]) and
                head["kind"] == "begin" and tail["kind"] == "end" and
                all(head[k] == v for k,v in b.items()) and all(tail[k] == v for k,v in e.items()), "RPC/source/trace identity")
        known = set(head["layers"])
        require(len(known) == 60 and known == set(frozen["layers"]), "Layer registry")
        groups = defaultdict(list)
        for i, event in enumerate(calls,1):
            shape = (event["max_q"],event["max_k"],event["head_dim"])
            require(event["kind"] == "call" and "error" not in event and event["call"] == i and
                    event["layer"] in known and event["launches"], "Missing or failed observed dispatch")
            for launch in event["launches"]:
                kw, meta = dict(launch["kwargs"]), dict(launch["compiled"])
                binary = launch["compiled_hash"]
                require(re.fullmatch(r"[0-9a-f]{64}", binary) and "PV_ACCUMULATE" not in kw, "Compiler identity/options")
                q, k, h = shape
                group_key = (q,k,h)
                groups[group_key].append((event["layer"],meta["num_warps"],binary))
                geometry[(h, meta["num_warps"], meta["num_stages"])] += 1
                binaries[(h,meta["num_warps"],meta["num_stages"])].add(binary)
                window = h == 256 and q == 2048
                if q == 2048:
                    require(k in (2048,4096) and h in (256,512) and event["num_seqs"] == 1
                            and len(event["launches"]) == 1, "Full chunk")
                    want = (16,8,32,16,256,4,stage,[257,4]) if window else (32,4,16,32,512,8,1,[513,1])
                    actual = tuple(kw[n] for n in ("BLOCK_M","BLOCK_Q","TILE_SIZE","BLOCK_SIZE","HEAD_SIZE"))
                    require((*actual,meta["num_warps"],meta["num_stages"],launch["grid"]) == want
                            and not kw["IS_3D"] and meta["num_ctas"] == 1, "Unexpected compiled full-chunk launch")
                    if window:
                        require(("num_stages" not in kw) if stage == 3 else (kw.get("num_stages") == stage), "Window stage dispatch")
                        kw.pop("num_stages",None)
                        meta.pop("num_stages")
                        meta.pop("shared")
                        binary = None
                sig[json.dumps([rank,shape,event["layer"],event["num_seqs"],event["q"],event["k"],
                                launch["grid"],kw,meta,binary],sort_keys=True,separators=(",",":"))] += 1
        for k in (2048,4096):
            layer_sets = []
            for h, count in ((256,50),(512,10)):
                rows = groups[(2048,k,h)]
                observed = {r[0] for r in rows}
                require(len(rows) == len(observed) == count, "Incomplete per-layer launch coverage")
                layer_sets.append(observed)
            require(layer_sets[0] | layer_sets[1] == known, "Layer partition")
        reported = {(g["max_q"], g["max_k"], g["head_dim"]):g for g in e["summary"]["groups"]}
        require(set(groups) == set(reported) and e["summary"]["errors"] == 0 and len(calls) == e["summary"]["calls"]
                and sum(map(len,groups.values())) == e["summary"]["launches"], "Worker/server counts")
        for shape, rows in groups.items():
            g = reported[shape]
            require(g["launches"] == len(rows) and g["pv_absent"] == g["launches"] and
                    Counter(str(r[1]) for r in rows) == g["compiled_num_warps"] and
                    sorted({r[2] for r in rows}) == g["compiled_hashes"], "Observer histogram")
        rank_logs.append({"rank":rank,"pid":ident[1],"calls":len(calls),"launches":sum(map(len,groups.values())),
                          "raw_sha256":sha(data)})
    return sig, geometry, binaries, rank_logs


def natural_wire(root, role, doc, wire):
    arm = CONTROL if role == "baseline" else role
    folder = root/role/"long-quality"/f"doc-{doc['sample']}"
    req, resp = wire["exchange"](folder)
    ids = req["prompt"]
    require(req["request_id"] == doc["request_ids"][arm] and resp["id"] == doc["response_ids"][arm] and
            re.fullmatch("[0-9a-f]{32}",req["cache_salt"]) and
            req["model"] == resp["model"] == MODEL and req["temperature"] == 0 and req["max_tokens"] == 64 and
            req["prompt_logprobs"] == 1 and req["return_token_ids"] and req["ignore_eos"], "Natural request")
    choice, = resp["choices"]
    require(ids == choice["prompt_token_ids"] and len(ids) == resp["usage"]["prompt_tokens"] == 4096 and
            len(choice["token_ids"]) == resp["usage"]["completion_tokens"] == 64 and choice["finish_reason"] == "length"
            and wire["ids_sha"](ids) == doc["input_sha256"], "Natural completion lengths/inputs")
    rows = doc["per_token"]
    field = "baseline_nll" if role == "baseline" else "candidate_nll"
    for pos, row in zip(wire["POSITIONS"], rows, strict=True):
        cell = choice["prompt_logprobs"][pos][str(ids[pos])]
        lp = cell["logprob"] if isinstance(cell,dict) else cell
        require(math.isfinite(lp) and lp <= 0 and (pos, ids[pos], -lp) == (row["position"], row["token_id"], row[field]),
                f"Gold score mismatch at {pos}")
    require(choice["token_ids"] == doc["greedy_ids"][arm], "Recorded greedy differs from HTTP")
    return req, choice["token_ids"]


def natural(root, wire, scalar_check, private):
    if private:
        samples_path = root/"long-quality-samples.json"
        require(sha(samples_path.read_bytes()) == SAMPLE_FILE, "Samples SHA256")
        samples = load(samples_path)
        comparison = load(root/"long-quality-compare.json")
    else:
        samples = load(root/"wikitext-input-provenance.json")
        comparison = load(root/"long-quality-scalar-comparison.json")
    require(samples["parquet_sha256"] == comparison["parquet_sha256"] == PARQUET and
            samples["tokenizer_sha256"] == comparison["tokenizer_sha256"] == TOKENIZER and
            comparison["source_sha256"] == dict(zip(NAMES,HASHES)) and
            [d["sample"] for d in samples["documents"]] == list(wire["WINDOWS"]), "Study provenance")
    all_rows, docs, secrets, respids = [], [], set(), set()
    traces = {role:Counter() for role in ARMS}
    binaries = {role:defaultdict(set) for role in ARMS}
    for src, doc in zip(samples["documents"],comparison["documents"],strict=True):
        require(src["sample"] == doc["sample"] and (src["offset"],src["input_sha256"]) == wire["WINDOWS"][doc["sample"]]
                and src["input_sha256"] == doc["input_sha256"], "Wrong article window")
        if private:
            require(wire["ids_sha"](src["input_ids"]) == src["input_sha256"], "Private input digest")
        shapes, ranks, records = [], {}, []
        for role, arm, stage in zip(ARMS,NAMES,(3,1),strict=True):
            d = root/role/"long-quality"/f"doc-{src['sample']}"
            before, after = [wire["counters"](d/f"{phase}.prom.gz") for phase in ("before","after")]
            require({k:after[k]-before[k] for k in before} == LOCAL, "Natural prompt counters")
            shape, counts, bins, per_rank = launch_records(root,role,doc,wire,stage)
            traces[role].update(counts)
            for k, keys in bins.items():
                binaries[role][k].update(keys)
            ranks[arm] = per_rank
            shapes.append(shape)
            rid = doc["response_ids"][arm]
            require(rid not in respids, "Duplicate response ID")
            respids.add(rid)
            if private:
                req, ids = natural_wire(root,role,doc,wire)
                salt = req.pop("cache_salt")
                req.pop("request_id")
                require(salt not in secrets and req["prompt"] == src["input_ids"], "Natural salt or input")
                secrets.add(salt)
                records.append((req,ids))
        require(shapes[0] == shapes[1], "Difference beyond intended stage-1 target")
        if private:
            require(records[0][0] == records[1][0], "Unpaired natural sampling")
            ids = [v[1] for v in records]
            first = next((i for i,(a,b) in enumerate(zip(*ids,strict=True)) if a != b),None)
            require(first == doc["first_different_index"], "Greedy mismatch")
            out_hashes = {arm:wire["ids_sha"](v) for arm,v in zip(NAMES,ids,strict=True)}
        else:
            out_hashes = doc["greedy_output_ids_sha256_le_uint32"]
            require(set(doc["greedy_output_lengths"].values()) == {64} and
                    (doc["first_different_index"] is None) == (len(set(out_hashes.values())) == 1), "Public greedy witness")
        rows = doc["per_token"]
        require([x["position"] for x in rows] == wire["POSITIONS"] and [x["block"] for x in rows] == [1]*128+[2]*128,"Gold positions")
        scalar_check(doc["summary"],rows)
        for i in (0,1):
            scalar_check(doc["block_summaries"][i], rows[128*i:128*(i+1)])
        all_rows.extend(rows)
        docs.append({"sample":doc["sample"],"input_sha256":doc["input_sha256"],"offset":src["offset"],
                     "greedy_ids_sha256":out_hashes, "first_different_index":doc["first_different_index"],
                     "scores":doc["summary"],"blocks":doc["block_summaries"],"raw_rank_logs":ranks})
    scalar_check(comparison["summary"],all_rows)
    for i in (1,2):
        scalar_check(comparison["block_summaries"][i-1],[r for r in all_rows if r["block"] == i])
    diffs = sum(v["baseline_nll"] != v["candidate_nll"] for v in all_rows)
    greeds = sum(d["first_different_index"] is not None for d in docs)
    gate = {"passed":diffs == greeds == 0,"gold_positions":len(all_rows),"different_gold_nll":diffs,
            "greedy_documents":len(docs),"different_greedy_documents":greeds}
    require(gate == comparison["gate"], "Onsite long-quality gate")
    coverage = {label:[{"head_dim":h,"compiled_num_warps":w,"compiled_num_stages":s,"launches":n,
                        "compiled_hashes":sorted(binaries[role][h,w,s])} for (h,w,s),n in sorted(traces[role].items())]
                for role,label in zip(ARMS,NAMES,strict=True)}
    return {"scope":"Four fixed 4096-token WikiText windows; absolute NLL uses 1024 preselected positions. Worker traces were enabled solely for these requests.",
            "parquet_sha256":PARQUET,"tokenizer_sha256":TOKENIZER,"gate":gate,"score_summary":comparison["summary"],
            "block_summaries":comparison["block_summaries"],"launches":coverage,"documents":docs}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--repo",type=Path,default=Path.cwd(),help="Repository root (default: current directory)")
    p.add_argument("--private",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    require(__debug__, "Run without python -O; the archived SSE replayer uses assertions")
    sse, wire, scalar = setup(args.repo)
    result = {"scope":"One process lifetime per arm, candidate and control executed sequentially; three timed repetitions at each length.",
              "run_status":int((args.root/"status").read_text()), "runtime":environment(args.root),
              "performance":perf(args.root,sse), "fixed_qa":sse["quality"](args.root,ARMS),
              "natural_quality":natural(args.root,wire,scalar,args.private)}
    with args.output.open("x",encoding="utf-8",newline="\n") as dest:
        json.dump(result,dest,ensure_ascii=False,indent=2,allow_nan=False)
        dest.write("\n")


if __name__ == "__main__":
    main()
