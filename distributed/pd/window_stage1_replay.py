import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import tarfile
from tempfile import TemporaryDirectory

from sweep import percentiles
from window_stage1_prepare import CANDIDATE_SHA, CONTROL_SHA
from window_stage1_service import fixture, metric_deltas, PROMPT_COUNTERS, token_sha, ZERO_COUNTERS


ARMS = ("baseline", "stage1")
NAMES = ("warmup-0", "measured-1", "measured-2", "measured-3")
HISTORIES = (2048, 4096, 6144, 8192)
BASELINE_KEY = "a0d9eb66fad643bd48c11a79f901d99f55d9a3a116d42fc241ad8c07838dc870"
GLOBAL_KEY = "629a7d390427359d10ecb5cb6b5007439dd0931a771857f9fed9d73cdc707f66"
FORMAL_KV_BYTES = 24696061952


def need(condition, message):
    if not condition:
        raise ValueError(message)


def raw(path):
    return path.read_bytes() if path.exists() else gzip.decompress(path.with_name(path.name + ".gz").read_bytes())


def record(folder, filename):
    return json.loads(raw(folder / filename))


def check_wave(directory, name, vocabulary, natural=False):
    row = record(directory, name + ".json")
    inputs, outputs = (4096, 64) if natural else (8192, 2 if name == "observed-8192-2" else 128)
    expected_seed = 1751 if natural else 678
    payload, response = row["payload_without_prompt"], row["response"]
    need(row["name"] == name and row["accepted"] and row["prompt_tokens"] == inputs
         and payload["max_tokens"] == outputs and payload["seed"] == expected_seed and payload["temperature"] == 0
         and payload["ignore_eos"] is True and payload["add_special_tokens"] is False,
         f"Unexpected workload settings in {directory.name}/{name}")
    if not natural:
        phase, repeat = name.split("-") if outputs == 128 else ("diagnostic", "0")
        need(response["prompt_echo_ids"] == fixture(vocabulary, inputs, outputs, phase, int(repeat)), "Prompt replay mismatch")
    else:
        doc = record(directory, "natural-input.json")["sample"]
        need(doc["input_sha256"] == row["prompt_sha256"], "Natural sample source differs from the recorded prompt")

    if response.get("redacted_natural_tokens") is True:
        need(natural and "output_token_ids" not in response and "prompt_echo_ids" not in response
             and response["output_count"] == outputs and response["prompt_echo_count"] == inputs,
             "Unexpected natural redaction")
        prompt_sha, output_sha = response["prompt_echo_sha256"], response["output_sha256"]
    else:
        need(len(response["prompt_echo_ids"]) == inputs and len(response["output_token_ids"]) == outputs,
             "Engine token counts differ from the configured request")
        prompt_sha, output_sha = (token_sha(response[f]) for f in ("prompt_echo_ids", "output_token_ids"))
    need(prompt_sha == row["prompt_sha256"] and output_sha == row["output_sha256"], "Token hash mismatch")
    need(response["done"] and response["finishes"] == [["length", None]] and "error" not in response
         and tuple(response["usage"][k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")) ==
         (inputs, outputs, inputs + outputs), "Response finish or usage changed")

    request_id, = response["request_ids"]
    need(bool(re.fullmatch(r"cmpl-[a-f0-9-]{36}", request_id)), "Missing direct proxy identity in the SSE stream")
    transfer_hash = hashlib.sha256(f"xfer-{request_id[5:]}".encode()).hexdigest()
    tx = sorted(row["connector_events"], key=lambda e: e["rank"])
    need([e["rank"] for e in tx] == [0, 1] and all(e["kind"] == "transfer" and e["role"] == "kv_producer"
         and e["request_hashes"] == [transfer_hash] and e["bytes"] > 0 and e["descriptors"] > 0
         and e["duration_s"] > 0 and row["wave_start_ns"] <= e["clock_ns"] <= row["wave_end_ns"] for e in tx),
         "Producer ranks did not transfer this request independently and successfully")
    counters = metric_deltas(row["before"], row["after"])
    need(row["deltas"] == counters and tuple(counters["prefill"][k] for k in PROMPT_COUNTERS) == (inputs, 0, 0)
         and tuple(counters["decode"][k] for k in PROMPT_COUNTERS) == (0, 0, inputs)
         and all(c[k] == 0 for c in counters.values() for k in ZERO_COUNTERS), "Prompt or error counter mismatch")

    chunks = response["chunk_arrivals"]
    start, end = response["start_ns"], response["end_ns"]
    first, last = chunks[0][0], chunks[-1][0]
    finish_tx = max(e["clock_ns"] for e in tx)
    need(row["wave_start_ns"] <= start <= finish_tx <= first <= last <= end <= row["wave_end_ns"]
         and sum(n for _, n in chunks) == outputs and all(a[0] <= b[0] for a, b in zip(chunks, chunks[1:])),
         "Invalid transfer or token arrival times")
    result = {"ttft_ms": (first - start) / 1e6, "e2e_ms": (end - start) / 1e6,
              "wave_ms": (row["wave_end_ns"] - row["wave_start_ns"]) / 1e6,
              "handoff_ms": (finish_tx - row["wave_start_ns"]) / 1e6,
              "after_handoff_to_first_ms": (first - finish_tx) / 1e6,
              "tpot_ms": (last - first) / 1e6 / (outputs - 1),
              "itl_ms": [(b[0] - a[0]) / 1e6 for a, b in zip(chunks, chunks[1:])]
              if all(n == 1 for _, n in chunks) else None}
    need(all(row[key] == value for key, value in result.items()), "Derived timing differs from capture")
    return {**result, "rank_bytes": [e["bytes"] for e in tx], "rank_descriptors": [e["descriptors"] for e in tx],
            "rank_transfer_ms": [e["duration_s"] * 1000 for e in tx], "request_transfer_sha256": transfer_hash,
            "deltas": counters, "prompt_sha256": prompt_sha, "output_sha256": output_sha,
            "output_ids": response.get("output_token_ids"), "finish": response["finishes"],
            "cache_salt": payload["cache_salt"]}


def rank_trace(directory, rank, stage):
    path = directory / f"trace-rank-{rank}.jsonl"
    rows = [json.loads(line) for line in raw(path).splitlines()]
    start, *calls, end = rows
    target_sha = CANDIDATE_SHA if stage == 1 else CONTROL_SHA
    need(start["kind"] == "begin" and end["kind"] == "end" and len(calls) == 240
         and start["source_sha256"] == end["source_sha256"] == target_sha
         and end["summary"]["errors"] == 0 and len(start["layers"]) == 60, "Incomplete rank observation")
    counts = Counter()
    signatures = {}
    layers = {}
    comparative = {}
    for row in calls:
        need(row["kind"] == "call" and not row.get("error") and row["num_seqs"] == 1 and row["max_q"] == 2048
             and row["max_k"] in HISTORIES and row["rank"] == rank and row["source_sha256"] == target_sha,
             "Unexpected source, length or rank in trace")
        dim, k = row["head_dim"], row["max_k"]
        key = dim, k
        counts[key] += 1
        layers.setdefault(key, set()).add(row["layer"])
        launch, = row["launches"]
        opts = launch["kwargs"]
        compile_meta = launch["compiled"]
        t = dim == 256
        expected_shape = [2048, 16, dim]
        expected_stride = [16 * dim, dim, 1]
        kv_stride = [65536, 512, 8192, 1] if t else [65536, 1024, 32768, 1]
        need(dim in (256, 512) and row["q"]["shape"] == expected_shape and row["q"]["stride"] == expected_stride
             and row["call_metadata"]["out"]["stride"] == expected_stride
             and row["k"]["stride"] == opts["value_cache_ptr"]["stride"] == kv_stride
             and opts["value_cache_ptr"]["offset"] - row["k"]["offset"] == dim
             and compile_meta["num_warps"] == 4 and compile_meta["num_stages"] == (stage if t else 1)
             and compile_meta["num_ctas"] == 1 and opts["IS_3D"] is False,
             "Native producer layout or compiled stage count changed")
        need(launch["kernel"] == "kernel_unified_attention" and launch["grid"] == ([257, 8] if t else [1025, 2])
             and tuple(opts[n] for n in ("BLOCK_M", "BLOCK_Q", "TILE_SIZE", "BLOCK_SIZE", "block_table_stride")) ==
             ((16, 8, 32, 16, 2080) if t else (16, 2, 16, 32, 1040))
             and opts["SLIDING_WINDOW"] == (1024 if t else 0), "Producer grid or tile changed")
        if not t or stage == 3:
            need(launch["compiled_hash"] == (BASELINE_KEY if t else GLOBAL_KEY), "Unchanged compiled key differs")
        signature = {"launch": launch, "q": row["q"], "k": row["k"], "layer": row["layer"]}
        comparative[(dim, k, row["layer"])] = signature
        signatures.setdefault(dim, {"q": row["q"], "k": row["k"], "grid": launch["grid"],
                                    "compiler": compile_meta, "compiled_hash": launch["compiled_hash"]})
    need(counts == Counter({(dim, k): n for dim, n in ((256, 50), (512, 10)) for k in HISTORIES})
         and all(len(layers[k]) == n for k, n in counts.items()), "Unexpected layer coverage per Prefill step")
    return {"rank": rank, "calls": len(calls), "h256_calls": 200, "h512_calls": 40,
            "signatures": {str(k): v for k, v in signatures.items()}}, comparative


def capacity(run):
    sizes = {}
    for role in ("prefill", "decode"):
        args = raw(run / role / "command.sh").decode()
        logs = raw(run / role / "stdout.log").decode(errors="replace")
        matches = re.findall(r"GPU KV cache size: ([\d,]+) tokens", logs)
        need(len(matches) == 1 and f"--kv-cache-memory-bytes {FORMAL_KV_BYTES}" in args, "Missing fixed KV budget")
        for name in ("stdout.log", "stderr.log"):
            lines = raw(run / role / name).decode(errors="replace").splitlines()
            need(not any(re.search(r"mooncake_connector\.py", line) and re.search(
                r"timeout waiting for P side ready|timed out|failed to (pull|send|recv)|failed transfer|transfer failed|err_reqs|\bERROR\b",
                line, re.IGNORECASE)
                         for line in lines), f"Native connector failure recorded at {run.name}/{role}")
        sizes[role] = int(matches[0].replace(",", ""))
    return sizes


def source_proof(directory, arms):
    target = CANDIDATE_SHA if arms == "stage1" else CONTROL_SHA
    expected = {"kv_producer": target, "kv_consumer": CONTROL_SHA}
    need(record(directory, "overlays.json") == expected and raw(directory / "run.status").strip() == b"0",
         "Overlay hashes differ or deployment failed")
    release = record(directory, "port-release.json")
    need(not release["still_listening"] and not release["cleanup_errors"]
         and b"no process found" in raw(directory / "released-gpu.txt").lower(), "Deployment cleanup failed")
    loaded = {}
    for role, source in expected.items():
        workers = [record(directory / "worker-evidence" / role / "startup", f"rank-{r}.json") for r in (0, 1)]
        need([row["rank"] for row in workers] == [0, 1] and all(row["source_sha256"] == source
             and len(row["layers"]) == 60 for row in workers), f"Worker module selection changed for {role}")
        loaded[role] = [{k: w[k] for k in ("rank", "source_sha256", "backend_sha256")} for w in workers]
    return loaded


def summarize(root):
    manifest = root / "sha256.json"
    if manifest.exists():
        for name, info in json.loads(manifest.read_bytes()).items():
            path = (root / name).resolve()
            need(path.is_relative_to(root.resolve()), "Unexpected archive member")
            entry = path.read_bytes()
            need(len(entry) == info["bytes"] and hashlib.sha256(entry).hexdigest() == info["sha256"],
                 f"Archive member changed: {name}")
    runs = {name: root / name for name in ("diagnostic", *ARMS)}
    vocabulary = {name: record(path, "workload.json")["vocabulary"] for name, path in runs.items()}
    need(vocabulary["diagnostic"] == vocabulary["baseline"] == vocabulary["stage1"], "Tokenizer vocabulary changed")
    quality = {name: check_wave(path, "natural", vocabulary[name], natural=True) for name, path in runs.items() if name in ARMS}
    documents = [record(runs[name], "natural-input.json") for name in ARMS]
    need(documents[0] == documents[1], "Natural inputs are different")
    observed = {name: check_wave(path, "observed-8192-2", vocabulary[name]) for name, path in runs.items()}
    pairs = [{arm: check_wave(runs[arm], name, vocabulary[arm]) for arm in ARMS} for name in NAMES]
    for row in [*pairs, quality, observed]:
        a, b = row["baseline"], row["stage1"]
        same = ("prompt_sha256", "output_sha256", "output_ids", "finish", "rank_bytes", "rank_descriptors", "deltas")
        need(all(a[k] == b[k] for k in same), "Paired outputs, bytes, geometry or counters differed")
    need(observed["diagnostic"]["output_ids"] == observed["baseline"]["output_ids"], "Independent diagnostic output changed")
    salts = [w["cache_salt"] for row in [*pairs, quality, observed] for w in row.values()]
    need(len(salts) == len(set(salts)), "A cache salt was reused")
    sem = {arm: record(runs[arm], "semantic.json")["response"]["choices"][0]["message"]["content"] for arm in ARMS}
    need(all(re.fullmatch(r"\s*42[.!]?\s*", text or "") for text in sem.values()), "Arithmetic quality regression")

    capacities = {name: capacity(runs[name]) for name in ARMS}
    need(capacities["baseline"] == capacities["stage1"], "Measured deployments have differing KV capacities")
    loaded = {name: source_proof(path, name) for name, path in runs.items()}
    need(loaded["baseline"]["kv_consumer"] == loaded["stage1"]["kv_consumer"], "Decode source changed")
    traces = {name: [rank_trace(path, rank, 1 if name == "stage1" else 3) for rank in (0, 1)]
              for name, path in runs.items()}
    stage_keys = set()
    for rank in (0, 1):
        old, new = [traces[name][rank][1] for name in ARMS]
        need(old.keys() == new.keys(), "Paired trace has different layer coverage")
        for key, a in old.items():
            b = new[key]
            if key[0] != 256:
                need(a == b, "Non-target specialization changed")
                continue
            before, after = a["launch"], b["launch"]
            need(a["q"] == b["q"] and a["k"] == b["k"] and before["grid"] == after["grid"]
                 and after["kwargs"] == dict(before["kwargs"], num_stages=1)
                 and 0 < after["compiled"]["shared"] < before["compiled"]["shared"]
                 and after["compiled_hash"] != before["compiled_hash"], "Target launch changed outside num_stages")
            stage_keys.add(after["compiled_hash"])
    micro = record(root / "micro", "measurements.json")
    target_cases = [c for c in micro["cases"] if c["target"]]
    need(micro["status"] == "passed" and len(target_cases) == len(HISTORIES)
         and all(c["status"] == "passed" and c["bf16_bits"]["mismatches"] == 0 for c in micro["cases"])
         and len(stage_keys) == 1
         and {c["variants"]["stage1"]["launches"][0]["compiled_hash"] for c in target_cases} == stage_keys,
         "Device micro-benchmark did not verify the service specialization")

    timed = pairs[1:]
    round_metrics = ("ttft_ms", "e2e_ms", "wave_ms", "tpot_ms", "handoff_ms", "after_handoff_to_first_ms")
    medians = {arm: {**{k: median(p[arm][k] for p in timed) for k in round_metrics},
                    "itl_ms": percentiles([v for p in timed for v in p[arm]["itl_ms"] or []]),
                    "single_token_chunk_requests": sum(p[arm]["itl_ms"] is not None for p in timed),
                    "output_tokens_per_s": median(128000 / p[arm]["wave_ms"] for p in timed),
                    "rank_transfer_ms": percentiles([v for p in timed for v in p[arm]["rank_transfer_ms"]])}
               for arm in ARMS}
    ratios = {k: (medians["stage1"][k] / medians["baseline"][k] - 1) * 100 for k in round_metrics}
    gates = {"all_paired_ttft_improve": all(p["stage1"]["ttft_ms"] < p["baseline"]["ttft_ms"] for p in timed),
             "median_ttft_reduction_at_least_5_percent": ratios["ttft_ms"] <= -5,
             "no_paired_e2e_regression": all(p["stage1"]["e2e_ms"] <= p["baseline"]["e2e_ms"] for p in timed),
             "all_paired_handoffs_earlier": all(p["stage1"]["handoff_ms"] < p["baseline"]["handoff_ms"] for p in timed)}

    def compact(row):
        return {**{k: v for k, v in row.items() if k not in ("output_ids", "itl_ms")},
                "itl_ms": percentiles(row["itl_ms"] or [])}

    return {"passed_performance_gate": all(gates.values()), "performance_gates": gates, "medians": medians,
            "median_change_pct": ratios, "paired_rounds": {name: {arm: compact(row) for arm, row in pair.items()}
                for name, pair in zip(NAMES, pairs, strict=True)},
            "exact_performance_output_ids": {"formal_pairs": len(timed), "formal_positions": 128 * len(timed),
                                             "warmup_pairs": 1, "warmup_positions": 128},
            "source_proofs": loaded, "kv_capacity_tokens": capacities,
            "natural": {"input": documents[0], "output_ids_match": True, "output_sha256": quality["baseline"]["output_sha256"],
                        "output_tokens": 64, "finish": quality["baseline"]["finish"]},
            "semantic_answers": sem, "observed_waves": {name: compact(row) for name, row in observed.items()},
            "launches": {name: [trace[0] for trace in rows] for name, rows in traces.items()},
            "micro": [{"name": c["name"], "target": c["target"], "bf16_bits": c["bf16_bits"],
                       "median_us": c["median_us"]} for c in micro["cases"]]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Independently replay a Mooncake TP2 Prefill A/B")
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.root.is_file():
        with TemporaryDirectory() as folder, tarfile.open(args.root) as bundle:
            bundle.extractall(folder, filter="data")
            result = summarize(Path(folder))
    else:
        result = summarize(args.root)
    with TemporaryDirectory(dir=args.out.parent) as folder:
        pending = Path(folder) / args.out.name
        pending.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode("utf-8"))
        pending.replace(args.out)
