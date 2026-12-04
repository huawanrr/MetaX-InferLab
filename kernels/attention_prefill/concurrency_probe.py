"""Diagnose four concurrent requests on the accepted stage1 service, outside formal timing.

The warm wave has no observer. The second wave uses the same four inputs with
fresh salts and a late-attached host launch observer. Graph-replayed calls are
not represented by the Python observer; observed durations are diagnostic only.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
import shlex
import sys
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import serving_compare as perf
from window_prepare import VARIANTS
from window_serving import source_counts, graph_receipt, check_pool

ARM = "window_stage1_q2048"
SOURCE = VARIANTS[ARM].sha256
LENGTH, LANES = 8192, 4


def need(test, message):
    if not test:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def exchange(base, route, body, folder):
    folder.mkdir(parents=True, exist_ok=False)
    raw = json.dumps(body, separators=(",", ":")).encode()
    (folder / "request.json").write_bytes(raw)
    req = Request(base.rstrip("/") + route, data=raw, headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=40) as response:
            data = response.read()
            perf.save(folder / "http.json", {"status": response.status, "route": route})
    except HTTPError as error:
        (folder / "response.body").write_bytes(error.read())
        perf.save(folder / "http.json", {"status": error.code, "route": route})
        raise
    (folder / "response.body").write_bytes(data)
    return json.loads(data)


def rpc_body(action, tag=None):
    kw = {"action": action}
    if tag is not None:
        kw["tag"] = tag
    return {"method": "inferlab_quality_trace", "kwargs": kw, "timeout": 30}


def receipts(folder, action, workers, tag=None):
    need(read(folder / "request.json") == rpc_body(action, tag), "Wrong observer RPC request")
    need(read(folder / "http.json") == {"status": 200, "route": "/collective_rpc"}, "RPC HTTP failed")
    rows = sorted(read(folder / "response.body")["results"], key=lambda r: r["rank"])
    need(len(rows) == 4 and [r["rank"] for r in rows] == list(range(4)), "Expected four rank receipts")
    for row, worker in zip(rows, workers, strict=True):
        need(all(row[k] == worker[k] for k in ("rank", "pid", "source_sha256"))
             and row["source_sha256"] == SOURCE, "Observer worker identity changed")
        if action == "status":
            need(row["active"] is False, "Observer already attached")
        else:
            need(row["action"] == action and row["tag"] == tag, "Wrong observer action or tag")
    return rows


def rpc(base, folder, action, workers, tag=None):
    exchange(base, "/collective_rpc", rpc_body(action, tag), folder)
    return receipts(folder, action, workers, tag)


def fixture(vocab, lane):
    return random.Random(f"inferlab-window-c4-v1/{LENGTH}/{lane}").choices(vocab, k=LENGTH)


def request(prompt, salt):
    return {"model": perf.MODEL, "prompt": prompt, "max_tokens": perf.OUTPUT,
            "ignore_eos": True, "temperature": 0, "seed": 678, "add_special_tokens": False,
            "stream": True, "return_token_ids": True, "stream_options": {"include_usage": True},
            "cache_salt": salt}


def wave(base, folder, prompts, timeout, *, phase=None, repeat=0):
    need(len(prompts) == LANES and all(len(p) == LENGTH for p in prompts), "Expected four 8192-token inputs")
    folder.mkdir()
    before = perf.metrics(base, folder / "before.prom.gz")
    released = []
    gate = threading.Barrier(LANES + 1, action=lambda: released.append(time.perf_counter_ns()), timeout=30)

    def lane(index):
        dest = folder / f"lane-{index}"
        dest.mkdir()
        req = request(prompts[index], uuid4().hex)
        row = {"lane": index, "inputs": LENGTH, "cache_salt": req["cache_salt"],
               "prompt_ids_sha256": perf.ids_hash(prompts[index]), "errors": []}
        try:
            gate.wait()
            perf.stream(base, dest, req, row, timeout)
        except Exception as error:
            row["errors"].append(f"{type(error).__name__}: {error}")
        finally:
            perf.save(dest / "result.json", row)
        return row

    with ThreadPoolExecutor(max_workers=LANES) as pool:
        jobs = [pool.submit(lane, i) for i in range(LANES)]
        try:
            gate.wait()
        except BaseException:
            gate.abort()
            raise
        # Wait for every request before closing the observer, including a failed lane.
        rows = [job.result() for job in jobs]
        wall = (time.perf_counter_ns() - released[0]) / 1e6
    deadline = time.monotonic() + 20
    expected = {"local_compute": LANES * LENGTH, "local_cache_hit": 0, "external_kv_transfer": 0}
    while True:
        after = perf.metrics(base, folder / "after.prom.gz")
        delta = {s: after[s] - before[s] for s in perf.SOURCES}
        if delta == expected or time.monotonic() >= deadline or any(r["errors"] for r in rows):
            break
        time.sleep(.25)
    perf.save(folder / "wave.json", {"phase": phase or folder.name, "repeat": repeat, "wave_wall_ms": wall,
              "wall_scope": "Client barrier release through all four lane futures returning, including raw persistence and parsing.",
              "prompt_source_deltas": delta, "rows": rows})
    need(not any(r["errors"] for r in rows), "At least one stream failed; all lane receipts were retained")
    need(delta == expected, f"Unexpected whole-wave prompt sources: {delta}")
    print(folder.name, [(r["lane"], round(r["ttft_ms"], 2), round(r["wall_ms"], 2)) for r in rows], flush=True)


def read_wave(folder, prompts):
    wave_data = read(folder / "wave.json")
    before, after = (source_counts(folder / f"{p}.prom.gz") for p in ("before", "after"))
    need({s: after[s] - before[s] for s in perf.SOURCES} == wave_data["prompt_source_deltas"] ==
         {"local_compute": LANES * LENGTH, "local_cache_hit": 0, "external_kv_transfer": 0},
         "Whole-wave prompt-source replay failed")
    rows = []
    for lane in range(LANES):
        dest = folder / f"lane-{lane}"
        saved = read(dest / "result.json")
        req = json.loads(gzip.decompress((dest / "request.json.gz").read_bytes()))
        need(re.fullmatch(r"[0-9a-f]{32}", req["cache_salt"]) and req == request(prompts[lane], req["cache_salt"]),
             "Lane input or request settings changed")
        timings = read(dest / "line-arrivals-ms.json")
        need(timings and all(math.isfinite(t) and t >= 0 for t in timings)
             and all(a <= b for a, b in zip(timings, timings[1:])), "Invalid SSE timestamps")
        lines = gzip.decompress((dest / "response.sse.gz").read_bytes()).splitlines(keepends=True)
        replay = {}
        perf.parse_events(zip(timings, lines, strict=True), prompts[lane], replay)
        need(not saved["errors"] and saved["lane"] == lane and saved["inputs"] == LENGTH
             and saved["prompt_ids_sha256"] == perf.ids_hash(prompts[lane])
             and saved["cache_salt"] == req["cache_salt"] and all(saved[k] == v for k, v in replay.items())
             and saved["wall_ms"] >= timings[-1], "Saved lane differs from raw stream")
        rows.append(saved)
    need(rows == wave_data["rows"], "Wave and lane receipts differ")
    return rows


replay_wave = read_wave


def preflight(base, arm_dir, out):
    from window_prepare import verify
    manifest = verify(arm_dir.parent / "modules", ARM)
    need(manifest["modules"][ARM] == SOURCE, "Prepared stage1 source differs")
    workers = [read(p) for p in sorted((arm_dir / "provenance").glob("rank-*.json"))]
    need([r["rank"] for r in workers] == list(range(4)) and len({r["pid"] for r in workers}) == 4,
         "Expected four distinct startup workers")
    for row in workers:
        need(row["source_sha256"] == SOURCE and Path(row["source"]).parts[-3:] == ("modules", ARM, "triton_unified_attention.py")
             and len(set(row["layers"])) == 60 and row["runtime_environment"] ==
             {"VLLM_SERVER_DEV_MODE": "1", "PYTHONFAULTHANDLER": "1"}, "Wrong worker provenance")
    lines = (arm_dir / "server/command.sh").read_text().splitlines()
    argv = shlex.split(next(x for x in lines if x.startswith("exec ")))
    need(argv[:4] == ["exec", "vllm", "serve", "/data/models/" + perf.MODEL] and
         [shlex.split(x) for x in lines if x.startswith("export CUDA_VISIBLE_DEVICES=")] ==
         [["export", "CUDA_VISIBLE_DEVICES=0,1,2,3"]], "Wrong model or device selection")
    for flag, value in {"--tensor-parallel-size": "4", "--dtype": "bfloat16", "--served-model-name": perf.MODEL,
                        "--max-model-len": "33280", "--max-num-seqs": "4", "--max-num-batched-tokens": "2048",
                        "--kv-cache-memory-bytes": str(36 * 1024**3), "--host": "127.0.0.1",
                        "--worker-cls": "concurrency_worker.ConcurrencyWorker", "--attention-backend": "TRITON_ATTN"}.items():
        need(argv.count(flag) == 1 and argv[argv.index(flag)+1] == value, f"Wrong runtime option {flag}")
    need(all(argv.count(x) == 1 for x in ("--enable-chunked-prefill", "--enable-prefix-caching", "--language-model-only"))
         and not any(x in argv for x in ("--profiler-config", "--enforce-eager")), "Wrong probe runtime configuration")
    runtime = {"workers": workers, "argv": argv, "graph": graph_receipt(arm_dir / "server"),
               "pool": check_pool(arm_dir / "kv-before")}
    perf.save(out / "runtime.json", runtime)
    return workers


def trace_summary(raw, begin, end):
    lines = [json.loads(x) for x in raw.splitlines()]
    first, *calls, last = lines
    need(first["kind"] == "begin" and last["kind"] == "end" and
         all(first[k] == v for k, v in begin.items()) and all(last[k] == v for k, v in end.items()),
         "Trace endpoints do not match rank RPC receipts")
    need(len(first["layers"]) == len(set(first["layers"])) == 60, "Expected sixty live attention layers")
    counts, targets, samples, launches = Counter(), Counter(), {}, 0
    for index, row in enumerate(calls, 1):
        need(row["kind"] == "call" and row["call"] == index and "error" not in row and
             row["layer"] in first["layers"] and row["launches"] and
             all(row[k] == begin[k] for k in ("rank", "pid", "tag", "source_sha256")), "Invalid raw launch identity")
        dim, total, nq, ns, nk = row["head_dim"], row["q"]["shape"][0], row["max_q"], row["num_seqs"], row["max_k"]
        need(dim in (256, 512) and 1 <= ns <= 4 and 1 <= nq <= total and nq <= 2048,
             "Unexpected observed text workload geometry")
        sample_key = f"s{ns}-q{total}-m{nq}"
        need(row["geometry_sample_key"] == sample_key and "v" in row and "out" in row,
             "Missing diagnostic tensor views or geometry key")
        if row["query_lengths_sampled_now"]:
            need(sample_key not in samples, "A geometry was sampled more than once")
            sample = row["first_geometry_sample"]
            offsets = sample["cu_seqlens_q"]
            need(len(offsets) == ns + 1 and offsets[0] == 0 and offsets[-1] <= total
                 and all(type(v) is int for v in offsets) and all(a <= b for a, b in zip(offsets, offsets[1:]))
                 and sample["query_lengths"] == [b-a for a,b in zip(offsets,offsets[1:])]
                 and (sample["num_seqs"], sample["total_q"], sample["max_q"]) == (ns,total,nq), "Invalid geometry sample")
            samples[sample_key] = sample
        else:
            need(sample_key in samples and "first_geometry_sample" not in row, "Missing first geometry sample")
        for launch in row["launches"]:
            meta = launch["compiled"]
            need(re.fullmatch(r"[0-9a-f]{64}", launch["compiled_hash"]) and
                 all(type(meta[k]) is int and meta[k] > 0 for k in ("num_warps", "num_stages", "num_ctas")),
                 "Missing executable compiler metadata")
            key = (ns, total, nq, nk, dim, meta["num_warps"], meta["num_stages"],
                   tuple(launch["grid"]), launch["compiled_hash"])
            counts[key] += 1
            if dim == 256 and nq > 1:
                targets["observed_window_prefill_launches"] += 1
                targets["stage1_launches" if meta["num_stages"] == 1 else "other_stage_launches"] += 1
                if (ns, total, nq) == (1, 2048, 2048):
                    targets["full_single_sequence_geometry"] += 1
            launches += 1
    need(end["summary"]["errors"] == 0 and end["summary"]["calls"] == len(calls)
         and end["summary"]["launches"] == launches and calls, "RPC totals differ from raw calls")
    return {"rank": begin["rank"], "pid": begin["pid"], "source_sha256": SOURCE,
            "raw_sha256": sha256(raw).hexdigest(), "calls": len(calls), "launches": launches,
            "window_prefill": dict(targets), "first_geometry_samples": samples, "groups": [
                {"num_seqs": k[0], "total_q": k[1], "max_q": k[2], "max_k": k[3], "head_dim": k[4],
                 "num_warps": k[5], "num_stages": k[6], "grid": k[7], "compiled_hash": k[8], "launches": count}
                for k, count in sorted(counts.items())]}


def summarize(root):
    manifest = read(root / "manifest.json")
    need(manifest["arm"] == ARM and manifest["source_sha256"] == SOURCE and manifest["concurrency"] == LANES,
         "Wrong probe identity")
    vocab = manifest["vocab"]
    prompts = [fixture(vocab, i) for i in range(LANES)]
    need(len({perf.ids_hash(p) for p in prompts}) == LANES, "Inputs must differ across lanes")
    warm, observed = (replay_wave(root / phase, prompts) for phase in ("warmup", "observed"))
    need(len({r["cache_salt"] for r in warm + observed}) == 2 * LANES
         and len({r["response_id"] for r in warm + observed}) == 2 * LANES, "Request salts or response IDs repeated")
    workers = manifest["workers"]
    receipts(root / "status-before", "status", workers)
    receipts(root / "status-after", "status", workers)
    begin = receipts(root / "begin", "begin", workers, manifest["tag"])
    end = receipts(root / "end", "end", workers, manifest["tag"])
    ranks = [trace_summary(gzip.decompress((root / f"rank-{r}.jsonl.gz").read_bytes()), begin[r], end[r])
             for r in range(4)]
    pairs = [{"lane": i, "ids_equal": a["token_ids"] == b["token_ids"], "text_equal": a["text"] == b["text"],
              "warmup_ttft_ms": a["ttft_ms"], "observed_ttft_ms": b["ttft_ms"],
              "warmup_wall_ms": a["wall_ms"], "observed_wall_ms": b["wall_ms"]}
             for i, (a, b) in enumerate(zip(warm, observed, strict=True))]
    return {"arm": ARM, "source_sha256": SOURCE, "inputs": LENGTH, "outputs": perf.OUTPUT,
            "concurrency": LANES, "scope": "One unobserved warm wave and one observed wave; no formal performance comparison. "
            "Host launch records exclude graph-replayed calls. Per-sequence query lengths are sampled only once per geometry; "
            "later batches with the same geometry can have different lengths.",
            "pairs": pairs, "all_outputs_exact": all(r["ids_equal"] and r["text_equal"] for r in pairs), "ranks": ranks}


def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    try:
        workers = preflight(args.base, args.arm_dir, out)
        with urlopen(args.base.rstrip("/") + "/v1/models", timeout=20) as response:
            models = json.load(response)
        perf.save(out / "models.json", models)
        need(len(models["data"]) == 1 and models["data"][0]["id"] == perf.MODEL
             and models["data"][0]["max_model_len"] == 33280, "Wrong model or context")
        tokenized = exchange(args.base, "/tokenize", {"model": perf.MODEL, "prompt": perf.CORPUS,
                               "add_special_tokens": False}, out / "tokenize")
        vocab = tokenized["tokens"]
        need(vocab and all(type(t) is int and t >= 0 for t in vocab), "Invalid fixture vocabulary")
        tag = "c4-" + uuid4().hex
        perf.save(out / "manifest.json", {"arm": ARM, "source_sha256": SOURCE, "model": perf.MODEL,
                  "concurrency": LANES, "vocab": vocab, "tag": tag, "workers": workers,
                  "prompt_seed": f"inferlab-window-c4-v1/{LENGTH}/LANE", "started_utc": perf.utc()})
        prompts = [fixture(vocab, i) for i in range(LANES)]
        rpc(args.base, out / "status-before", "status", workers)
        wave(args.base, out / "warmup", prompts, args.timeout)
        primary = None
        try:
            rpc(args.base, out / "begin", "begin", workers, tag)
            wave(args.base, out / "observed", prompts, args.timeout)
        except BaseException as error:
            primary = error
            raise
        finally:
            try:
                ends = rpc(args.base, out / "end", "end", workers, tag)
                for row in ends:
                    path = Path(row["path"])
                    need(path.name == f"rank-{row['rank']}.jsonl" and path.parent.name == tag
                         and path.parents[1].resolve() == (args.arm_dir / "quality-trace").resolve(),
                         "Unexpected worker trace location")
                    (out / (path.name + ".gz")).write_bytes(gzip.compress(path.read_bytes(), mtime=0))
            except BaseException as cleanup:
                perf.save(out / "end-error.json", {"error": f"{type(cleanup).__name__}: {cleanup}"})
                if primary is None:
                    raise
        rpc(args.base, out / "status-after", "status", workers)
        summary = summarize(out)
        perf.save(out / "summary.json", summary)
        need(summary["all_outputs_exact"], "Warm and observed outputs differ; raw evidence and summary were retained")
    except BaseException as error:
        perf.save(out / "error.json", {"error": f"{type(error).__name__}: {error}"})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    take = modes.add_parser("run")
    take.add_argument("--base", required=True)
    take.add_argument("--arm-dir", type=Path, required=True)
    take.add_argument("--out", type=Path, required=True)
    take.add_argument("--timeout", type=float, default=900)
    replay = modes.add_parser("summarize")
    replay.add_argument("--root", type=Path, required=True)
    replay.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        need(args.timeout > 0, "Timeout must be positive")
        run(args)
    else:
        perf.save(args.out, summarize(args.root))
