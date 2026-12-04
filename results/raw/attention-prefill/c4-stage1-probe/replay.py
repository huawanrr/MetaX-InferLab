"""Recompute the completed C4 diagnostic and audit the earlier operator stop."""
import argparse
from collections import Counter
from datetime import datetime
import gzip
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import struct
import tarfile

HERE = Path(__file__).resolve().parent
MODEL = "gemma-4-31B-it"
ARM = "window_stage1_q2048"
SOURCE = "26efa2bd6370bf968b51d69b90a5353b4fedd4df426a2b1bcb75308a5221275d"
SUCCESS = "c4-window-probe-fixed-3wXqia"
INITIAL = "c4-window-probe-xkXVjE"
ARCHIVES = {
    SUCCESS: (423405, "2dcdd1a8f317d4d16f65c7ab062c9ba7953164ae8b9fe4b5ac5d8ef5b1efeb43"),
    INITIAL: (72580, "9a9539001cbc5f827f97bfbcf8718d8e321d144623f40f8f344e131f626cf70f"),
}
COMPILED = {
    (256, 1, 4): ("6ba20d8bcde4af144b2b0174f3f333817407154d409280c1e3eaae222e5bae68", 25600),
    (256, 3, 4): ("4b50cb704850aa8ceac69d16cdfdf5ad222187bca32d73250436da781141c52b", 58368),
    (512, 1, 8): ("5f85404e348e4b0cb023a0db5871999302b2a54aac5a229b4169369eb0d54bb9", 65536),
    (512, 1, 4): ("8c5c12a8a60e20372feb87706251e16b62844a9124047f06a2b7a71884803eed", 49152),
}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def ids_hash(value):
    return sha256(struct.pack(f"<{len(value)}I", *value)).hexdigest()


class Archive:
    def __init__(self, directory, stem):
        path = directory / (stem + ".tar.gz")
        raw = path.read_bytes()
        need((len(raw), sha256(raw).hexdigest()) == ARCHIVES[stem], "Original archive changed")
        self.tar = tarfile.open(path)
        self.prefix = stem + "/"

    def raw(self, path):
        return self.tar.extractfile(self.prefix + path).read()

    def data(self, path):
        raw = self.raw(path)
        return json.loads(gzip.decompress(raw) if path.endswith(".gz") else raw)

    def text(self, path):
        return self.raw(path).decode()


def source_files(archive):
    files = {}
    for line in archive.text("run/source.sha256").splitlines():
        digest, name = line.split(maxsplit=1)
        need(sha256(archive.raw("run/source/" + name)).hexdigest() == digest, "Archived source changed")
        files[name] = digest
    need(len(files) == 17, "Unexpected source manifest")
    modules = archive.data("run/modules/manifest.json")
    for arm, digest in modules["modules"].items():
        need(sha256(archive.raw(f"run/modules/{arm}/triton_unified_attention.py")).hexdigest() == digest,
             "Prepared module changed")
    need(modules["modules"][ARM] == SOURCE, "The accepted stage1 module changed")
    return files


def metrics(raw):
    result = {}
    for line in raw.decode().splitlines():
        match = re.fullmatch(r'(vllm:[\w:]+)\{(.*)\} ([0-9.eE+-]+)', line)
        if match:
            name, labels, value = match.groups()
            result.setdefault(name, []).append((dict(re.findall(r'(\w+)="([^"]*)"', labels)), float(value)))
    return result


def prompt_counts(raw):
    rows = metrics(raw)["vllm:prompt_tokens_by_source_total"]
    need(len(rows) == 3 and all(r["engine"] == "0" and r["model_name"] == MODEL for r, _ in rows),
         "Wrong prompt counter labels")
    return {r["source"]: value for r, value in rows}


def request(archive, phase, lane, prompt):
    folder = f"run/{ARM}/requests/{phase}/lane-{lane}/"
    req = archive.data(folder + "request.json.gz")
    salt = req["cache_salt"]
    need(re.fullmatch(r"[0-9a-f]{32}", salt) and req == {
        "model": MODEL, "prompt": prompt, "max_tokens": 128, "ignore_eos": True,
        "temperature": 0, "seed": 678, "add_special_tokens": False, "stream": True,
        "return_token_ids": True, "stream_options": {"include_usage": True}, "cache_salt": salt,
    }, "Request contract changed")
    raw = gzip.decompress(archive.raw(folder + "response.sse.gz"))
    lines = raw.splitlines()
    arrivals = archive.data(folder + "line-arrivals-ms.json")
    need(len(lines) == len(arrivals) and all(a <= b for a, b in zip(arrivals, arrivals[1:])), "SSE timing changed")
    ids, text, chunks, echoes, finishes, usage, response_ids, done = [], [], [], [], [], [], set(), []
    for line, tick in zip(lines, arrivals, strict=True):
        if not line:
            continue
        need(line.startswith(b"data: "), "Unexpected SSE frame")
        body = line[6:]
        if body == b"[DONE]":
            done.append(tick)
            continue
        need(not done, "Data follows the DONE frame")
        data = json.loads(body)
        need(data["model"] == MODEL and "error" not in data, "SSE server error")
        response_ids.add(data["id"])
        if data.get("usage"):
            usage.append(data["usage"])
        for choice in data["choices"]:
            need(choice["index"] == 0, "Unexpected choice")
            if choice.get("prompt_token_ids") is not None:
                echoes.append(choice["prompt_token_ids"])
            token_ids = choice.get("token_ids") or []
            ids.extend(token_ids)
            text.append(choice["text"])
            if token_ids:
                chunks.append([tick, len(token_ids)])
            if choice.get("finish_reason"):
                finishes.append(choice["finish_reason"])
    need(len(ids) == 128 and all(type(v) is int and v >= 0 for v in ids) and echoes == [prompt]
         and finishes == ["length"] and len(done) == len(response_ids) == 1
         and usage == [{"prompt_tokens": 8192, "completion_tokens": 128, "total_tokens": 8320}],
         "Incomplete or inconsistent SSE response")
    text = "".join(text)
    saved = archive.data(folder + "result.json")
    observed = {"lane": lane, "inputs": 8192, "cache_salt": salt, "token_ids": ids,
                "prompt_ids_sha256": ids_hash(prompt),
                "output_ids_sha256": ids_hash(ids), "text": text,
                "text_sha256": sha256(text.encode()).hexdigest(), "errors": [],
                "token_chunks_ms_and_count": chunks, "prompt_echo_seen": True, "done": True,
                "response_id": next(iter(response_ids)), "finish_reason": "length", "usage": usage[0]}
    need(all(saved[k] == value for k, value in observed.items()), "Saved lane result differs from SSE")
    ttft = chunks[0][0]
    tpot = (chunks[-1][0] - ttft) / 127
    need(saved["ttft_ms"] == ttft and saved["tpot_ms"] == tpot and saved["wall_ms"] >= done[0], "Lane timing differs")
    return {"lane": lane, "phase": phase, "salt": salt, "response_id": saved["response_id"],
            "input_sha256": observed["prompt_ids_sha256"], "output_sha256": observed["output_ids_sha256"],
            "text_sha256": observed["text_sha256"], "raw_sse_sha256": sha256(raw).hexdigest(),
            "input_tokens": len(prompt), "output_tokens": len(ids), "started_utc": saved["started_utc"],
            "ended_utc": saved["ended_utc"], "ttft_ms": ttft, "tpot_ms": tpot,
            "done_arrival_ms": done[0], "wall_ms": saved["wall_ms"]}


def wave(archive, phase, prompts):
    base = f"run/{ARM}/requests/{phase}/"
    before, after = [prompt_counts(gzip.decompress(archive.raw(base + p + ".prom.gz"))) for p in ("before", "after")]
    delta = {k: after[k] - before[k] for k in before}
    need(delta == {"local_compute": 32768, "local_cache_hit": 0, "external_kv_transfer": 0}, "Prompt sources changed")
    rows = [request(archive, phase, lane, prompt) for lane, prompt in enumerate(prompts)]
    need(max(datetime.fromisoformat(r["started_utc"]) for r in rows)
         < min(datetime.fromisoformat(r["ended_utc"]) for r in rows), "HTTP lanes did not overlap")
    saved = archive.data(base + "wave.json")
    need(saved["prompt_source_deltas"] == delta and len(saved["rows"]) == 4, "Wave summary changed")
    return {"phase": phase, "prompt_sources": delta, "requests": rows}


def trace(archive, rank, start, end, startup):
    raw = gzip.decompress(archive.raw(f"run/{ARM}/requests/rank-{rank}.jsonl.gz"))
    begin, *calls, last = [json.loads(line) for line in raw.splitlines()]
    need(begin["kind"] == "begin" and last["kind"] == "end" and begin["tensor_contents_read"] is True
         and all(begin[k] == v for k, v in start.items()) and all(last[k] == v for k, v in end.items()), "RPC/trace mismatch")
    need(len(calls) == 1020 and set(begin["layers"]) == set(startup["layers"]), "Wrong call or layer count")
    samples, geometry, groups, partition, steps = {}, Counter(), {}, None, []
    identities = {k: start[k] for k in ("rank", "pid", "tag", "source_sha256")}
    need(identities["source_sha256"] == SOURCE and identities["pid"] == startup["pid"], "Wrong live source or worker")
    for index, row in enumerate(calls, 1):
        need(row["kind"] == "call" and row["call"] == index and "error" not in row
             and all(row[k] == v for k, v in identities.items()) and len(row["launches"]) == 1, "Invalid call identity")
        dim, ns, total, mq, mk = row["head_dim"], row["num_seqs"], row["q"]["shape"][0], row["max_q"], row["max_k"]
        need(dim in (256, 512) and 1 <= ns <= 4 and 1 < mq <= total <= 2048, "Wrong Prefill geometry")
        for name in ("q", "out"):
            need(row[name] == {"shape": [total, 8, dim], "stride": [8 * dim, dim, 1], "dtype": "torch.bfloat16", "offset": 0}, "Q/out changed")
        page, heads, stride = (16, 4, [32768, 2048, 512, 1]) if dim == 256 else (32, 1, [32768, 1024, 1024, 1])
        for name, offset in (("k", 0), ("v", dim)):
            need(row[name] == {"shape": [58982, page, heads, dim], "stride": stride, "dtype": "torch.bfloat16", "offset": offset}, "K/V changed")
        single = ns == 1 and total == mq == 2048
        target = dim == 256 and total == 2048 and 2 <= ns <= 4 and mq == 2049 - ns
        if dim == 256:
            bm, bq, tile, stages, warps = 16, 8, 32, 1 if single else 3, 4
        else:
            bm, bq, tile, stages, warps = (32, 4, 16, 1, 8) if mq == 2048 else (16, 2, 16, 1, 4)
        kw = {"BLOCK_M": bm, "BLOCK_Q": bq, "TILE_SIZE": tile, "BLOCK_SIZE": page, "HEAD_SIZE": dim, "IS_3D": False}
        if stages == 1:
            kw["num_stages"] = 1
        if warps == 8:
            kw["num_warps"] = 8
        digest, shared = COMPILED[dim, stages, warps]
        launch = row["launches"][0]
        need(launch == {"grid": [total // bq + ns, heads], "kwargs": kw, "compiled_hash": digest,
                        "compiled": {"num_warps": warps, "num_stages": stages, "num_ctas": 1, "shared": shared}}, "Launch metadata changed")
        key = f"s{ns}-q{total}-m{mq}"
        need(row["geometry_sample_key"] == key, "Wrong sample key")
        if row["query_lengths_sampled_now"]:
            sample = row["first_geometry_sample"]
            offsets = sample["cu_seqlens_q"]
            lengths = [b - a for a, b in zip(offsets, offsets[1:])]
            need(key not in samples and offsets[0] == 0 and offsets[-1] == total and len(offsets) == ns + 1
                 and all(type(v) is int and v > 0 for v in lengths) and max(lengths) == mq
                 and sample == {"cu_seqlens_q": offsets, "query_lengths": lengths, "num_seqs": ns, "total_q": total, "max_q": mq}, "Invalid first sample")
            samples[key] = sample
        else:
            need("first_geometry_sample" not in row, "Repeated sample claims")
        need(key in samples, "Missing first geometry sample")
        geometry[(ns, total, mq, dim, stages, target)] += 1
        group = groups.setdefault((mq, mk, dim), {"calls": 0, "layers": set(), "hashes": set(), "warps": Counter()})
        group["calls"] += 1
        group["layers"].add(row["layer"])
        group["hashes"].add(digest)
        group["warps"][str(warps)] += 1
    for offset in range(0, len(calls), 60):
        rows = calls[offset:offset + 60]
        shape = {(r["num_seqs"], r["q"]["shape"][0], r["max_q"], r["max_k"]) for r in rows}
        current = {str(dim): sorted(r["layer"] for r in rows if r["head_dim"] == dim) for dim in (256, 512)}
        need(len(shape) == 1 and {r["layer"] for r in rows} == set(begin["layers"])
             and [len(current[str(d)]) for d in (256, 512)] == [50, 10]
             and (partition is None or current == partition), "Incomplete or inconsistent sixty-layer step")
        partition = current
        steps.append(list(shape.pop()))
    summary = end["summary"]
    need(summary["calls"] == summary["launches"] == 1020 and summary["errors"] == 0 and len(summary["groups"]) == len(groups), "RPC aggregate changed")
    for item in summary["groups"]:
        group = groups.pop(tuple(item[k] for k in ("max_q", "max_k", "head_dim")))
        need(item["calls"] == item["launches"] == item["pv_absent"] == item["pv_false"] == group["calls"]
             and item["errors"] == item["pv_true"] == 0 and item["layers"] == sorted(group["layers"])
             and item["distinct_layers"] == len(group["layers"]) and item["compiled_hashes"] == sorted(group["hashes"])
             and item["compiled_num_warps"] == dict(group["warps"]), "RPC group changed")
    records = [{"num_seqs": k[0], "total_q": k[1], "max_q": k[2], "head_dim": k[3], "stages": k[4],
                "future_mixed_target": k[5], "launches": n} for k, n in sorted(geometry.items())]
    window = [r for r in records if r["head_dim"] == 256]
    need(sum(r["launches"] for r in window) == 850 and sum(r["launches"] for r in window if r["stages"] == 1) == 200
         and sum(r["launches"] for r in window if r["future_mixed_target"]) == 500, "Window counts changed")
    return {"rank": rank, "pid": startup["pid"], "raw_sha256": sha256(raw).hexdigest(), "steps": steps,
            "layer_partition": partition, "prefill_launches": 1020, "h256_launches": 850, "h512_launches": 170,
            "h256_existing_stage1": 200, "h256_future_mixed_target_stage3": 500, "h256_other_stage3": 150,
            "geometry": records, "first_geometry_samples": samples}


def main(directory):
    archives = {name: Archive(directory, name) for name in ARCHIVES}
    saved_manifest = json.loads((directory / "artifact-manifest.json").read_bytes())
    for entry in saved_manifest["archives"]:
        name = entry["file"].removesuffix(".tar.gz")
        need((entry["bytes"], entry["sha256"]) == ARCHIVES[name], "Artifact manifest differs")
    for entry in saved_manifest["exposed_originals"]:
        name = entry["archive"].removesuffix(".tar.gz")
        raw = archives[name].tar.extractfile(entry["member"]).read()
        need((directory / entry["file"]).read_bytes() == raw and len(raw) == entry["bytes"]
             and sha256(raw).hexdigest() == entry["sha256"], "Exposed log differs from its original")
    success, initial = archives[SUCCESS], archives[INITIAL]
    sources, old_sources = source_files(success), source_files(initial)
    changed = [p for p in sources if sources[p] != old_sources[p]]
    need(changed == ["kernels/attention_prefill/concurrency_worker.py"], "Unexpected source change between attempts")
    need(success.text("run/status").strip() == "0" and initial.text("run/status").strip() == "1", "Wrong run outcomes")
    base = f"run/{ARM}/"
    config = success.data(base + "requests/manifest.json")
    need(config["arm"] == ARM and config["source_sha256"] == SOURCE and config["model"] == MODEL and config["concurrency"] == 4, "Wrong probe manifest")
    prompts = [random.Random(f"inferlab-window-c4-v1/8192/{lane}").choices(config["vocab"], k=8192) for lane in range(4)]
    need(len({ids_hash(p) for p in prompts}) == 4, "Duplicate lane prompts")
    waves = [wave(success, phase, prompts) for phase in ("warmup", "observed")]
    requests = [r for w in waves for r in w["requests"]]
    need(len({r["salt"] for r in requests}) == len({r["response_id"] for r in requests}) == 8, "Reused salt or response ID")
    need(all(a["input_sha256"] == b["input_sha256"] and a["output_sha256"] == b["output_sha256"]
             and a["text_sha256"] == b["text_sha256"] for a, b in zip(waves[0]["requests"], waves[1]["requests"], strict=True)), "Paired output differs")
    workers = [success.data(base + f"provenance/rank-{rank}.json") for rank in range(4)]
    need(workers == config["workers"] and len({r["pid"] for r in workers}) == 4, "Startup provenance changed")
    receipts = {}
    for action in ("status-before", "begin", "end", "status-after"):
        folder = base + "requests/" + action + "/"
        need(success.data(folder + "http.json") == {"status": 200, "route": "/collective_rpc"}, "RPC HTTP failure")
        rows = sorted(success.data(folder + "response.body")["results"], key=lambda r: r["rank"])
        need(len(rows) == 4 and all(r["rank"] == i and r["pid"] == workers[i]["pid"] and r["source_sha256"] == SOURCE for i, r in enumerate(rows)), "RPC worker changed")
        if action.startswith("status"):
            need(all(r["active"] is False for r in rows), "Observer not inactive at endpoint")
        else:
            need(all(r["tag"] == config["tag"] and r["action"] == action for r in rows), "RPC tag mismatch")
        receipts[action] = rows
    ranks = [trace(success, rank, receipts["begin"][rank], receipts["end"][rank], workers[rank]) for rank in range(4)]
    need(all(r["steps"] == ranks[0]["steps"] and r["layer_partition"] == ranks[0]["layer_partition"] for r in ranks), "TP ranks disagree")
    pools = []
    for phase in ("kv-before", "kv-after"):
        raw = gzip.decompress(success.raw(base + phase + "/metrics.prom.gz"))
        observation = success.data(base + phase + "/check.json")["observation"]
        parsed = metrics(raw)
        labels, value = parsed["vllm:cache_config_info"][0]
        need(len(parsed["vllm:cache_config_info"]) == 1 and value == 1 and labels["num_gpu_blocks"] == "58982"
             and labels["kv_cache_memory_bytes"] == "38654705664" and labels["enable_prefix_caching"] == "True"
             and parsed["vllm:num_preemptions_total"] == [({"engine": "0", "model_name": MODEL}, 0.0)]
             and observation["metrics_sha256"] == sha256(raw).hexdigest(), "KV pool changed")
        pools.append(observation)
    release = success.data(base + "release.json")
    need(release["ok"] is True and release["released"] is True and release["stop"]["returncode"] == 0
         and release["samples"][-1]["port_available"] is True and release["samples"][-1]["no_gpu_processes"] is True
         and "no process found" in release["samples"][-1]["mx_smi"]["stdout"], "Successful service was not released")
    stop, recovery = initial.data("operator-stop.json"), initial.data("operator-recovery.json")
    old_release = initial.data(base + "release.json")
    identity = initial.data(base + "server/server-identity.json")
    processes = recovery["processes"]
    need(len(processes) == 7 and processes[0]["identity"] == identity and all(p["pgid"] == p["sid"] == identity["pid"]
         and p["identity"]["boot_id"] == identity["boot_id"] and p["identity"]["start_ticks"] >= identity["start_ticks"] for p in processes), "Recovery identity mismatch")
    pids = {p["identity"]["pid"] for p in processes}
    signals = recovery["signals"]
    need(len(pids) == 7 and len(signals) == 13 and {p for p, s in signals if s == "TERM"} == pids
         and len({p for p, s in signals if s == "KILL"}) == 6 and all(p in pids and s in ("TERM", "KILL") for p, s in signals), "Recovery signal ledger differs")
    need(old_release["ok"] is False and old_release["released"] is False and old_release["elapsed_s"] >= old_release["timeout_s"] == 35
         and "did not exit after TERM" in old_release["stop"]["stderr"]
         and "no process found" in initial.text("operator-after-process.txt")
         and not any("/requests/" in n for n in initial.tar.getnames()), "Initial stop outcome changed")
    result = {"scope": "One unobserved warmup and one observed 8K:128 C4 diagnostic on the accepted stage1 source. Observer timings are not an optimization comparison; graph-replayed launches are outside the raw host trace.",
              "raw_directory": "results/raw/attention-prefill/c4-stage1-probe", "archives": saved_manifest["archives"],
              "source_sha256": SOURCE, "successful_source_commit": success.text("run/source-commit.txt").strip(),
              "verified_sources": sources, "only_source_file_changed_from_initial": changed,
              "request_count": 8, "unique_salts": 8, "warmup_observed_pairs_exact": 4,
              "paired_output_positions_exact": 512, "waves": waves, "ranks": ranks, "kv_snapshots": pools,
              "successful_release": {"ok": True, "elapsed_s": release["elapsed_s"], "finished_utc": release["finished_utc"]},
              "initial_attempt": {"outcome": "Operator-stopped before diagnostic requests after a CPU observer-stack review found missing caller-layer forwarding; not a model or GPU correctness failure.",
                                  "source_commit": initial.text("run/source-commit.txt").strip(), "stop": stop,
                                  "graceful_release_ok": False, "graceful_timeout_s": 35,
                                  "recovery": recovery, "after_gpu_processes": 0}}
    for archive in archives.values():
        archive.tar.close()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = main(args.directory)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print("PASS: 8 SSE responses, 8 salts, 4 exact output pairs, 4 ranks x 17 complete steps; source, pool, release and recovery verified.")
