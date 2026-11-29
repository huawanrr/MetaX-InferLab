"""Pair the compiled H256 pipeline-stage candidate with the accepted global-W8 service."""
import argparse
import gzip
import json
import math
import os
from pathlib import Path
import re
import shlex
from statistics import median
import sys
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_fixed_kv as kv
import serving_compare as perf
from window_prepare import CONTROL, verify

CANDIDATES = ("window_stage1_q2048", "window_stage2_q2048")
BUDGET = 36 * 1024**3
BLOCKS = 58982
METRICS = ("ttft_ms", "wall_ms", "tpot_ms", "output_tokens_per_s")


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def check_pool(directory):
    recorded = read(directory / "check.json")["observation"]
    observed = kv.inspect((directory / "models.json").read_bytes(),
                          gzip.decompress((directory / "metrics.prom.gz").read_bytes()), BUDGET)
    need(observed == recorded and observed["num_gpu_blocks"] == BLOCKS, "Expected the exact 36 GiB / 58982-block pool")
    return observed


def graph_receipt(server):
    stdout = (server / "stdout.log").read_text(errors="replace").splitlines()
    stderr = (server / "stderr.log").read_text(errors="replace").splitlines()
    configs = [l for l in stdout if "Initializing a V1 LLM engine" in l and "FULL_AND_PIECEWISE" in l
               and "'cudagraph_capture_sizes': [1, 2, 4]" in l]
    complete = [l for l in stdout if "Graph capturing finished" in l]
    groups = {mode: next((l for l in stderr if f"({mode})" in l and "3/3" in l), None)
              for mode in ("mixed prefill-decode, PIECEWISE", "decode, FULL")}
    need(len(configs) == 1 and complete and all(groups.values()), "Missing runtime graph configuration or completed captures")
    return {"engine_config": configs[0], "capture_complete": complete, "groups": groups}


def provenance(root, arm, candidate):
    base = root / arm
    manifest = verify(root / "modules", candidate)
    rows = [read(p) for p in sorted((base / "provenance").glob("rank-*.json"))]
    expected = manifest["modules"][arm]
    need([r["rank"] for r in rows] == [0, 1, 2, 3] and len({r["pid"] for r in rows}) == 4,
         "Missing distinct TP worker identities")
    for r in rows:
        # The recorded location is absolute on the original host. Use its module/arm
        # suffix so that the same check works after copying the run elsewhere.
        need(r["source_sha256"] == expected and Path(r["source"]).parts[-3:] ==
             ("modules", arm, "triton_unified_attention.py") and len(set(r["layers"])) == 60
             and r["runtime_environment"] == {"VLLM_SERVER_DEV_MODE": "1", "PYTHONFAULTHANDLER": "1"},
             "A rank loaded an unexpected module, layer set or runtime environment")
    command = (base / "server/command.sh").read_text().splitlines()
    argv = shlex.split(next(l for l in command if l.startswith("exec ")))
    model = "/data/models/" + perf.MODEL
    selection = [shlex.split(l) for l in command if l.startswith("export CUDA_VISIBLE_DEVICES=")]
    need(argv[:4] == ["exec", "vllm", "serve", model] and selection == [["export", "CUDA_VISIBLE_DEVICES=0,1,2,3"]],
         "Wrong model or GPU selection")
    expected_flags = {"--tensor-parallel-size": "4", "--dtype": "bfloat16", "--served-model-name": perf.MODEL,
                      "--max-model-len": "33280", "--max-num-seqs": "4", "--max-num-batched-tokens": "2048",
                      "--kv-cache-memory-bytes": str(BUDGET), "--host": "127.0.0.1",
                      "--worker-cls": "serving_worker.ServingWorker", "--attention-backend": "TRITON_ATTN"}
    for flag, value in expected_flags.items():
        need(argv.count(flag) == 1 and argv[argv.index(flag) + 1] == value, f"Wrong serving argument {flag}")
    for flag in ("--enable-chunked-prefill", "--enable-prefix-caching", "--language-model-only"):
        need(argv.count(flag) == 1, f"Missing serving argument {flag}")
    need(not any(x in argv for x in ("--profiler-config", "--enforce-eager")), "Unexpected performance instrumentation or eager mode")
    return {"argv": argv, "workers": rows, "graph": graph_receipt(base / "server")}


def preflight(args):
    runtime = provenance(args.root, args.arm, args.candidate_name)
    rows = runtime["workers"]
    for pid in [*(r["pid"] for r in rows), int((args.root / args.arm / "server/server.pid").read_text())]:
        os.kill(pid, 0)
    req = Request(args.base.rstrip("/") + "/collective_rpc",
                  data=json.dumps({"method": "inferlab_quality_trace", "kwargs": {"action": "status"}, "timeout": 30}).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=35) as result:
        reply = json.load(result)
    folder = args.root / args.arm
    perf.save(folder / "observer-before-performance.json", reply)
    actual = sorted(reply["results"], key=lambda r: r["rank"])
    need(len(actual) == 4 and all(not a["active"] and all(a[k] == r[k] for k in ("rank", "pid", "source_sha256"))
                                 for a, r in zip(actual, rows)), "Expected four uninstrumented workers before performance")
    runtime["pool"] = check_pool(folder / "kv-before")
    perf.save(folder / "runtime-before-performance.json", runtime)


def source_counts(path):
    source = {}
    for line in gzip.decompress(path.read_bytes()).decode().splitlines():
        if line.startswith("vllm:prompt_tokens_by_source_total{"):
            _, tags, value = kv.sample_line(line)
            name = tags["source"]
            need(name in perf.SOURCES and name not in source and tags["engine"] == "0"
                 and tags["model_name"] == perf.MODEL and value >= 0 and value == int(value), "Invalid prompt-source series")
            source[name] = int(value)
    need(set(source) == set(perf.SOURCES), "Missing prompt-source counters")
    return source


def read_request(directory, n, repeat, vocab):
    row, body = perf.read_wave(directory, n, repeat, vocab)
    folder = directory / f"i{n}-r{repeat}"
    arrivals = read(folder / "line-arrivals-ms.json")
    need(all(math.isfinite(x) and x >= 0 for x in arrivals) and all(a <= b for a, b in zip(arrivals, arrivals[1:])),
         "Invalid monotonic SSE arrivals")
    before, after = (source_counts(folder / f"{phase}.prom.gz") for phase in ("before", "after"))
    need({s: after[s] - before[s] for s in perf.SOURCES} == row["prompt_source_deltas"], "Raw prompt counters disagree")
    expected = {"model": perf.MODEL, "max_tokens": 128, "ignore_eos": True, "temperature": 0, "seed": 678,
                "add_special_tokens": False, "stream": True, "return_token_ids": True, "stream_options": {"include_usage": True}}
    need({k: v for k, v in body.items() if k != "prompt"} == expected, "Changed performance request arguments")
    need(row["phase"] == ("measured" if repeat else "warmup") and row["wall_ms"] >= arrivals[-1]
         and math.isclose(row["output_tokens_per_s"], 128000 / row["wall_ms"]), "Invalid response phase or wall clock")
    return row, body


def performance(baseline, candidate_dir, candidate):
    dirs = (baseline, candidate_dir)
    left, right = (read(p / "workload.json") for p in dirs)
    need((left["arm"], right["arm"]) == ("baseline", candidate)
         and left["baseline_variant"] == right["baseline_variant"] == CONTROL, "Wrong baseline or candidate identity")
    fields = ("model", "vocab", "vocab_sha256", "context", "profile", "concurrency", "request_seed", "sampling_temperature", "output_tokens")
    need(all(left[f] == right[f] for f in fields) and left["model"] == perf.MODEL and left["context"] == 33280
         and left["profile"] is False and left["concurrency"] == 1 and left["output_tokens"] == 128
         and left["vocab_sha256"] == perf.ids_hash(left["vocab"]), "Incompatible performance workloads")
    pairs, salts, ids = [], set(), set()
    for n, repeat in perf.SHAPES:
        (a, body_a), (b, body_b) = (read_request(d, n, repeat, left["vocab"]) for d in dirs)
        need(body_a == body_b, "The two arms received different inputs")
        for r in (a, b):
            salt, rid = r["cache_salt"], r["response_id"]
            need(re.fullmatch(r"[0-9a-f]{32}", salt) and salt not in salts and rid not in ids, "Duplicate request identity or salt")
            salts.add(salt)
            ids.add(rid)
        x, y = a["token_ids"], b["token_ids"]
        row = {"inputs": n, "repeat": repeat, "phase": a["phase"], "prompt_ids_sha256": a["prompt_ids_sha256"],
               "ids_equal": x == y, "text_equal": a["text"] == b["text"],
               "first_different_index": next((i for i, (u, v) in enumerate(zip(x, y, strict=True)) if u != v), None),
               "response_ids": [a["response_id"], b["response_id"]]}
        for key in METRICS:
            row[key] = {CONTROL: a[key], candidate: b[key], "candidate_minus_control": None if None in (a[key], b[key]) else b[key] - a[key]}
        pairs.append(row)
    summary = {}
    for n in perf.INPUTS:
        trials = [p for p in pairs if p["inputs"] == n and p["phase"] == "measured"]
        medians = {key: {arm: median(p[key][arm] for p in trials) for arm in (CONTROL, candidate, "candidate_minus_control")}
                   for key in METRICS if all(p[key]["candidate_minus_control"] is not None for p in trials)}
        for values in medians.values():
            values["relative_change_of_medians"] = values[candidate] / values[CONTROL] - 1
        summary[str(n)] = medians
    return {"baseline_variant": CONTROL, "candidate_variant": candidate, "formal_pairs": 6, "warmup_pairs": 2,
            "arm_order": [r["arm"] for r in sorted((left, right), key=lambda r: r["started_utc"])],
            "order_design": "One process lifetime per arm, so elapsed time/order effects are confounded.",
            "all_outputs_exact": all(p["ids_equal"] and p["text_equal"] for p in pairs), "pairs": pairs, "measured_medians": summary}


def compare(args):
    root, candidate = args.root, args.candidate_name
    arms = ("baseline", candidate)
    actual = {arm: provenance(root, arm, candidate) for arm in arms}
    for arm in arms:
        before = read(root / arm / "runtime-before-performance.json")
        need({k: before[k] for k in actual[arm]} == actual[arm], "Startup evidence changed")
        need(check_pool(root / arm / "kv-before") == before["pool"], "Before-performance KV evidence changed")
        check_pool(root / arm / "kv-after")
        need(read(root / arm / "release.json")["ok"] is True, "Serving arm has no successful release receipt")
    need(actual["baseline"]["argv"] == actual[candidate]["argv"], "Launch arguments differ")
    for a, b in zip(actual["baseline"]["workers"], actual[candidate]["workers"], strict=True):
        need(all(a[k] == b[k] for k in ("rank", "backend_sha256", "runtime_environment", "layers")), "Worker configurations differ")
    result = performance(root / "baseline/perf", root / candidate / "perf", candidate)
    need(result["arm_order"] == (root / "arm-order.txt").read_text().splitlines(), "Actual and reported arm orders differ")
    need(read(root / "kv-pair.json")["identical_pool"] and read(root / "kv-pair.json")["num_gpu_blocks"] == BLOCKS, "Cross-arm KV mismatch")
    for filename, data in (("runtime-pair.json", actual), ("performance-compare.json", result)):
        if (root / filename).exists():
            raise FileExistsError(root / filename)
        perf.save(root / filename, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    for command in ("run", "preflight", "compare"):
        p = modes.add_parser(command)
        p.add_argument("--candidate-name", choices=CANDIDATES, required=True)
        if command != "compare":
            p.add_argument("--base", required=True)
            p.add_argument("--arm", required=True)
        if command == "run":
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--timeout", type=int, default=1800)
        else:
            p.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    if args.command != "compare" and args.arm not in ("baseline", args.candidate_name):
        parser.error("Arm does not match the selected pair")
    if args.command == "run":
        args.baseline_variant = CONTROL
        perf.run(args)
    elif args.command == "preflight":
        preflight(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
