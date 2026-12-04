"""Formal C4 service comparison of accepted stage1 and the guarded mixed-batch extension."""
import argparse
import json
import math
from pathlib import Path
import shlex
from statistics import median
import sys
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import concurrency_probe as probe
import serving_compare as perf
from mixed_prepare import CONTROL, CANDIDATE, verify
from window_serving import check_pool, graph_receipt

ARMS = ("baseline", CANDIDATE)
REPEATS = tuple(range(4))
BUDGET = 36 * 1024**3


def need(test, message):
    if not test:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def provenance(root, arm):
    manifest = verify(root / "modules")
    base = root / arm
    workers = [read(p) for p in sorted((base / "provenance").glob("rank-*.json"))]
    need([r["rank"] for r in workers] == list(range(4)) and len({r["pid"] for r in workers}) == 4,
         "Expected four distinct startup workers")
    for row in workers:
        need(row["source_sha256"] == manifest["modules"][arm]
             and Path(row["source"]).parts[-3:] == ("modules", arm, "triton_unified_attention.py")
             and len(row["layers"]) == len(set(row["layers"])) == 60
             and row["runtime_environment"] == {"VLLM_SERVER_DEV_MODE": "1", "PYTHONFAULTHANDLER": "1"},
             "Unexpected live attention module, layers or environment")
    lines = (base / "server/command.sh").read_text().splitlines()
    argv = shlex.split(next(x for x in lines if x.startswith("exec ")))
    need(argv[:4] == ["exec", "vllm", "serve", "/data/models/" + perf.MODEL]
         and [shlex.split(x) for x in lines if x.startswith("export CUDA_VISIBLE_DEVICES=")] ==
         [["export", "CUDA_VISIBLE_DEVICES=0,1,2,3"]], "Wrong model or GPU selection")
    flags = {"--tensor-parallel-size": "4", "--dtype": "bfloat16", "--served-model-name": perf.MODEL,
             "--max-model-len": "33280", "--max-num-seqs": "4", "--max-num-batched-tokens": "2048",
             "--kv-cache-memory-bytes": str(BUDGET), "--gpu-memory-utilization": "0.85", "--host": "127.0.0.1",
             "--worker-cls": "concurrency_worker.ConcurrencyWorker", "--attention-backend": "TRITON_ATTN"}
    for flag, value in flags.items():
        need(argv.count(flag) == 1 and argv[argv.index(flag) + 1] == value, f"Wrong runtime argument: {flag}")
    need(all(argv.count(x) == 1 for x in ("--enable-chunked-prefill", "--enable-prefix-caching", "--language-model-only"))
         and not any(x in argv for x in ("--profiler-config", "--enforce-eager")), "Incorrect compiled runtime mode")
    config = json.loads(argv[argv.index("--compilation-config") + 1])
    need(config == {"mode": 3, "cudagraph_mode": "FULL_AND_PIECEWISE", "cudagraph_capture_sizes": [1, 2, 4],
                    "max_cudagraph_capture_size": 4}, "Different compile/graph configuration")
    return {"workers": workers, "argv": argv, "graph": graph_receipt(base / "server"),
            "modules": manifest["modules"], "baseline_variant": CONTROL, "candidate_variant": CANDIDATE}


def status_receipt(folder, workers):
    need(read(folder / "request.json") == probe.rpc_body("status")
         and read(folder / "http.json") == {"status": 200, "route": "/collective_rpc"}, "Wrong status RPC")
    rows = sorted(read(folder / "response.body")["results"], key=lambda r: r["rank"])
    need(len(rows) == 4 and all(a["active"] is False and all(a[k] == w[k] for k in
         ("rank", "pid", "source_sha256")) for a, w in zip(rows, workers, strict=True)),
         "Formal performance requires four uninstrumented expected workers")
    return rows


def status(base, folder, workers):
    probe.exchange(base, "/collective_rpc", probe.rpc_body("status"), folder)
    return status_receipt(folder, workers)


def preflight(args):
    runtime = provenance(args.root, args.arm)
    folder = args.root / args.arm
    runtime["pool"] = check_pool(folder / "kv-before")
    status(args.base, folder / "observer-before-performance", runtime["workers"])
    perf.save(folder / "runtime-before-performance.json", runtime)


def run(args):
    folder = args.root / args.arm / "perf"
    folder.mkdir(parents=True, exist_ok=False)
    runtime = read(args.root / args.arm / "runtime-before-performance.json")
    try:
        with urlopen(args.base.rstrip("/") + "/v1/models", timeout=20) as response:
            models = json.load(response)
        perf.save(folder / "models.json", models)
        need(len(models["data"]) == 1 and models["data"][0]["id"] == perf.MODEL
             and models["data"][0]["max_model_len"] == 33280, "Wrong serving model/context")
        tokenized = probe.exchange(args.base, "/tokenize", {"model": perf.MODEL, "prompt": perf.CORPUS,
                                    "add_special_tokens": False}, folder / "tokenize")
        vocab = tokenized["tokens"]
        need(vocab and all(type(x) is int and x >= 0 for x in vocab), "Invalid fixture vocabulary")
        perf.save(folder / "workload.json", {"arm": args.arm, "baseline_variant": CONTROL, "candidate_variant": CANDIDATE,
                  "source_sha256": runtime["modules"][args.arm], "model": perf.MODEL, "context": 33280,
                  "inputs": probe.LENGTH, "outputs": perf.OUTPUT, "concurrency": probe.LANES, "vocab": vocab,
                  "vocab_sha256": perf.ids_hash(vocab), "profile": False, "request_seed": 678,
                  "fixture": "concurrency_probe.fixture(vocab, 4 * repeat + lane)", "started_utc": perf.utc(),
                  "required_formal_repeats": [1, 2, 3], "warmup_repeat": 0})
        for repeat in REPEATS:
            status(args.base, folder / f"status-before-wave-{repeat}", runtime["workers"])
            prompts = [probe.fixture(vocab, 4 * repeat + lane) for lane in range(probe.LANES)]
            probe.wave(args.base, folder / f"wave-{repeat}", prompts, args.timeout,
                       phase="warmup" if repeat == 0 else "measured", repeat=repeat)
        status(args.base, folder / "status-after-performance", runtime["workers"])
        perf.save(folder / "completed.json", {"completed_utc": perf.utc(), "waves": 4, "requests": 16})
    except BaseException as error:
        perf.save(folder / "error.json", {"type": type(error).__name__, "detail": str(error)})
        raise


def distribution(values):
    if any(value is None for value in values):
        return {"values": values, "min": None, "median": None, "max": None}
    need(all(math.isfinite(v) and v >= 0 for v in values), "Invalid request latency")
    return {"values": values, "min": min(values), "median": median(values), "max": max(values)}


def read_arm(root, arm):
    folder = root / arm / "perf"
    need(not (folder / "error.json").exists(), "Performance arm recorded a failure")
    meta = read(folder / "workload.json")
    need(meta["arm"] == arm and meta["baseline_variant"] == CONTROL and meta["candidate_variant"] == CANDIDATE
         and (meta["model"], meta["context"], meta["inputs"], meta["outputs"], meta["concurrency"], meta["profile"],
              meta["request_seed"], meta["required_formal_repeats"], meta["warmup_repeat"]) ==
         (perf.MODEL, 33280, 8192, 128, 4, False, 678, [1, 2, 3], 0), "Wrong formal workload")
    need(meta["vocab_sha256"] == perf.ids_hash(meta["vocab"])
         and meta["source_sha256"] == verify(root / "modules")["modules"][arm], "Fixture or source identity differs")
    done = read(folder / "completed.json")
    need(done["waves"] == 4 and done["requests"] == 16
         and {p.name for p in folder.glob("wave-*")} == {f"wave-{i}" for i in REPEATS}, "Missing or extra performance waves")
    runtime = read(root / arm / "runtime-before-performance.json")
    status_receipt(folder / "status-after-performance", runtime["workers"])
    waves, all_rows = [], []
    for repeat in REPEATS:
        status_receipt(folder / f"status-before-wave-{repeat}", runtime["workers"])
        prompts = [probe.fixture(meta["vocab"], 4 * repeat + lane) for lane in range(probe.LANES)]
        rows = probe.read_wave(folder / f"wave-{repeat}", prompts)
        original = read(folder / f"wave-{repeat}" / "wave.json")
        need((original["repeat"], original["phase"]) == (repeat, "warmup" if repeat == 0 else "measured")
             and all(row["prompt_echo_seen"] for row in rows), "Incorrect wave identity or missing prompt echo")
        wall = original["wave_wall_ms"]
        need(math.isfinite(wall) and wall > 0 and wall >= max(r["wall_ms"] for r in rows), "Invalid wave completion duration")
        need(original["wall_scope"] == "Client barrier release through all four lane futures returning, including raw persistence and parsing.",
             "Unknown wave wall-time boundary")
        waves.append({"repeat": repeat, "phase": original["phase"], "wave_wall_ms": wall,
                      "output_tokens": 512, "output_tokens_per_s": 512000 / wall,
                      "ttft_ms": distribution([r["ttft_ms"] for r in rows]),
                      "tpot_ms": distribution([r["tpot_ms"] for r in rows]),
                      "request_wall_ms": distribution([r["wall_ms"] for r in rows])})
        all_rows.extend(rows)
    need(len({r["prompt_ids_sha256"] for r in all_rows}) == 16, "Lane fixtures repeated across waves")
    return meta, waves, all_rows


def performance(root):
    left, right = (read_arm(root, arm) for arm in ARMS)
    lm, lw, lr = left
    rm, rw, rr = right
    need(lm["vocab"] == rm["vocab"] and lm["fixture"] == rm["fixture"], "The two arms have different fixtures")
    need(len({r["cache_salt"] for r in lr + rr}) == 32 and len({r["response_id"] for r in lr + rr}) == 32,
         "Request salts or response IDs repeated")
    pairs = [{"repeat": index // 4, "lane": index % 4, "phase": "warmup" if index < 4 else "measured",
              "prompt_ids_sha256": a["prompt_ids_sha256"], "ids_equal": a["token_ids"] == b["token_ids"],
              "text_equal": a["text"] == b["text"], "response_ids": [a["response_id"], b["response_id"]]}
             for index, (a, b) in enumerate(zip(lr, rr, strict=True))]
    need(all(a["prompt_ids_sha256"] == b["prompt_ids_sha256"] for a, b in zip(lr, rr, strict=True)), "Paired inputs differ")
    per_arm = {}
    for arm, waves in zip(ARMS, (lw, rw), strict=True):
        measured = waves[1:]
        need([w["repeat"] for w in measured] == [1, 2, 3], "Exactly three formal waves required")
        result = {key: median(w[key] for w in measured) for key in ("wave_wall_ms", "output_tokens_per_s")}
        for key in ("ttft_ms", "tpot_ms", "request_wall_ms"):
            result[key] = {stat: median(w[key][stat] for w in measured) if all(w[key][stat] is not None for w in measured) else None
                           for stat in ("min", "median", "max")}
        per_arm[arm] = result
    changes = {key: per_arm[CANDIDATE][key] / per_arm["baseline"][key] - 1
               for key in ("wave_wall_ms", "output_tokens_per_s")}
    for key in ("ttft_ms", "tpot_ms", "request_wall_ms"):
        a, b = per_arm["baseline"][key]["median"], per_arm[CANDIDATE][key]["median"]
        changes[key + "_wave_median"] = None if a is None or b is None else b / a - 1
    order = [m["arm"] for m in sorted((lm, rm), key=lambda m: m["started_utc"])]
    need(order == list(ARMS), "Expected baseline-first order")
    return {"baseline_variant": CONTROL, "candidate_variant": CANDIDATE, "arm_order": order,
            "order_design": "One service lifetime per arm, baseline first; time/order effects are not separated.",
            "scope": "8192 input / 128 output, concurrency four. Each wave's throughput is 512 tokens divided by barrier-to-futures wall time, "
            "including client raw persistence. Distribution summaries are medians of three wave statistics, not pooled request percentiles.",
            "formal_wave_pairs": 3, "warmup_wave_pairs": 1, "formal_request_pairs": 12, "pairs": pairs,
            "all_outputs_exact": all(r["ids_equal"] and r["text_equal"] for r in pairs),
            "waves": dict(zip(ARMS, (lw, rw))), "medians_of_three_waves": per_arm, "relative_change_of_medians": changes}


def compare(args):
    root = args.root
    runtimes = {arm: provenance(root, arm) for arm in ARMS}
    observations = []
    for arm in ARMS:
        saved = read(root / arm / "runtime-before-performance.json")
        need({k: saved[k] for k in runtimes[arm]} == runtimes[arm], "Runtime provenance changed")
        need(check_pool(root / arm / "kv-before") == saved["pool"], "KV preflight evidence changed")
        status_receipt(root / arm / "observer-before-performance", saved["workers"])
        for phase in ("kv-before", "kv-after"):
            observation = check_pool(root / arm / phase)
            observations.append((observation["kv_cache_memory_bytes"], observation["num_gpu_blocks"],
                                 observation["cache_dtype"], observation["block_size"]))
        need(read(root / arm / "release.json")["ok"] is True, "An arm did not release successfully")
    need(len(set(observations)) == 1 and runtimes["baseline"]["argv"] == runtimes[CANDIDATE]["argv"],
         "KV geometry or process arguments differ across arms")
    for a, b in zip(runtimes["baseline"]["workers"], runtimes[CANDIDATE]["workers"], strict=True):
        need(all(a[k] == b[k] for k in ("rank", "layers", "runtime_environment", "backend_sha256")), "Worker backends differ")
    result = performance(root)
    need((root / "arm-order.txt").read_text().splitlines() == result["arm_order"], "Recorded arm order differs")
    for name in ("runtime-pair.json", "performance-compare.json"):
        need(not (root / name).exists(), "Refusing to overwrite a completed comparison")
    perf.save(root / "runtime-pair.json", runtimes)
    perf.save(root / "performance-compare.json", result)
    need(result["all_outputs_exact"], "Performance outputs differ; all raw outputs and the comparison were saved")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    for mode in ("preflight", "run", "compare"):
        child = modes.add_parser(mode)
        child.add_argument("--root", required=True, type=Path)
        if mode != "compare":
            child.add_argument("--base", required=True)
            child.add_argument("--arm", choices=ARMS, required=True)
        if mode == "run":
            child.add_argument("--timeout", type=float, default=1200)
    args = parser.parse_args()
    if args.command == "run":
        need(args.timeout > 0, "Timeout must be positive")
    {"preflight": preflight, "run": run, "compare": compare}[args.command](args)
