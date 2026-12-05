import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shlex
from statistics import median
import tarfile
from tempfile import TemporaryDirectory

from sweep import percentiles
from window_stage1_c4 import (
    CONCURRENCY, INPUT, OUTPUT, ROUND_NAMES, TRACE_NAME, audit_wave, performance_prompts,
)
from window_stage1_prepare import CANDIDATE_SHA, CONTROL_SHA
from window_stage1_replay import BASELINE_KEY, GLOBAL_KEY, HISTORIES, capacity, need, raw, record, source_proof


ARMS = ("baseline", "stage1")
NAMES = (*ROUND_NAMES, "natural", TRACE_NAME)
CANDIDATE_KEY = "3944c128d24e037d39edab5df5477826a4158dc8b2f4858531394f70e9ac35cb"


def wave_from_disk(run, name, vocabulary, documents):
    row = record(run, f"{name}.json")
    need(row["name"] == name, f"Unexpected capture label for {run.name}/{name}")
    facts = audit_wave(row)
    need(row["analysis"] == facts, "Recomputed wave differs from capture")
    if name == "natural":
        need([r["prompt_sha256"] for r in row["requests"]] == [doc["input_sha256"] for doc in documents],
             "Natural windows differ from the frozen four documents")
    else:
        phase, repeat = ("diagnostic", "0") if name == TRACE_NAME else name.split("-")
        prompts = performance_prompts(vocabulary, phase, int(repeat))
        for item, expected in zip(row["requests"], prompts, strict=True):
            need(item["response"]["prompt_echo_ids"] == expected, "Prompt echo differs from the frozen slot fixture")
    return row


def token_pair(left, right):
    pairs = []
    for a, b in zip(left["requests"], right["requests"], strict=True):
        need(a["slot"] == b["slot"] and a["prompt_sha256"] == b["prompt_sha256"], "Paired slots or prompts changed")
        opts_a, opts_b = [dict(row["payload_without_prompt"]) for row in (a, b)]
        salt_a, salt_b = [opts.pop("cache_salt") for opts in (opts_a, opts_b)]
        need(opts_a == opts_b and salt_a != salt_b, "Payload changed across arms beyond cache salt")
        token_a, token_b = [item["response"].get("output_token_ids") for item in (a, b)]
        match = a["output_sha256"] == b["output_sha256"] and token_a == token_b
        pair = {"slot": a["slot"], "prompt_sha256": a["prompt_sha256"], "output_sha256": {
            "baseline": a["output_sha256"], "stage1": b["output_sha256"]}, "output_ids_match": match,
            "finish_match": a["response"]["finishes"] == b["response"]["finishes"]}
        if not match and left["name"] != "natural":
            pair["first_different_index"] = next((i for i, (x, y) in enumerate(zip(token_a, token_b)) if x != y), None)
        pairs.append(pair)
    return pairs


def is_target(row, launch, geometry):
    q, k = row["q"], row["k"]
    call, kw = row["call_metadata"], launch["kwargs"]
    out, v = call["out"], kw["value_cache_ptr"]
    return (
        row["head_dim"] == 256 and row["max_q"] == 2048 and row["max_k"] in HISTORIES
        and row["num_seqs"] == 1 and geometry["q_offsets"] == [0, 2048]
        and q["shape"] == out["shape"] == [2048, 16, 256] and k["shape"][1:] == [16, 8, 256]
        and q["stride"] == out["stride"] == [4096, 256, 1]
        and k["stride"] == v["stride"] == [65536, 512, 8192, 1] and v["offset"] - k["offset"] == 256
        and call["block_table"]["stride"] == [2080, 1]
        and q["dtype"] == k["dtype"] == v["dtype"] == out["dtype"] == "torch.bfloat16"
        and call["kv_quant_mode"] == 0 and call["window_size"] == "(1023, 0)"
        and kw["USE_CAUSAL"] is True and kw["USE_PER_SEQ_CAUSAL"] is False
        and call["softmax_scale"] == 1.0 and call["softcap"] == 0 and call["chunk_lookback"] < 0
        and all(kw[name] is False for name in ("IS_3D", "USE_MM_PREFIX", "USE_R_SWA", "USE_TD",
                                                "USE_ALIBI_SLOPES", "USE_QQ_BIAS", "USE_SINKS", "USE_FP8"))
        and (kw["BLOCK_M"], kw["BLOCK_Q"], kw["TILE_SIZE"]) == (16, 8, 32)
    )


def rank_trace(run, rank, arm):
    rows = [json.loads(line) for line in raw(run / f"trace-rank-{rank}.jsonl").splitlines()]
    begin, *calls, end = rows
    sha = CONTROL_SHA if arm == "baseline" else CANDIDATE_SHA
    need(begin["kind"] == "begin" and end["kind"] == "end" and begin["tag"].startswith("pdc4-")
         and begin["tag"] == end["tag"] and begin["tensor_contents_read"] is True
         and begin["source_sha256"] == end["source_sha256"] == sha and begin["rank"] == end["rank"] == rank
         and end["summary"]["errors"] == 0 and end["summary"]["calls"] == len(calls), "Incomplete producer trace")
    steps = {}
    samples = {}
    counts = Counter()
    fallback = {}
    for sequence, row in enumerate(calls, 1):
        need(row["kind"] == "call" and row["call"] == sequence and row["rank"] == rank and row["source_sha256"] == sha
             and not row.get("error"), "Unexpected call index, rank, source or error")
        step = row["call_metadata"]["step"]
        steps.setdefault(step, []).append(row)
        geom_key = step, row["head_dim"], row["num_seqs"], tuple(row["q"]["shape"]), row["max_q"], row["max_k"]
        call = row["call_metadata"]
        if "q_offsets" in call:
            need(geom_key not in samples, "Duplicate forward-step geometry sample")
            samples[geom_key] = {field: call[field] for field in ("q_offsets", "kv_lengths")}
        geometry = samples[geom_key]
        q_offset = geometry["q_offsets"]
        q_lengths = tuple(b - a for a, b in zip(q_offset, q_offset[1:]))
        kv_lengths = tuple(geometry["kv_lengths"])
        need(len(q_lengths) == len(kv_lengths) == row["num_seqs"] and q_offset[0] == 0
             and q_offset[-1] <= row["q"]["shape"][0] and 0 < max(q_lengths) <= row["max_q"]
             and min(q_lengths) >= 0 and 0 < max(kv_lengths) <= row["max_k"], "Invalid sampled query or KV geometry")
        launch, *other = row["launches"]
        need(row["head_dim"] in (256, 512) and launch["kernel"] == "kernel_unified_attention"
             and set(e["kernel"] for e in other) <= {"reduce_segments"}, "Unexpected attention kernels")
        compiled = launch["compiled"]
        digest = launch["compiled_hash"]
        target = is_target(row, launch, geometry)
        if target:
            base = arm == "baseline"
            need(digest == (BASELINE_KEY if base else CANDIDATE_KEY) and launch["grid"] == [257, 8]
                 and compiled == {"num_warps": 4, "num_stages": 3 if base else 1, "num_ctas": 1,
                                  "shared": 58368 if base else 25600}, "Target kernel differs from the checked TP2 source")
        else:
            stages = 1 if row["head_dim"] == 512 else 3
            need(compiled["num_stages"] == stages, "A fallback kernel received the candidate's stage setting")
            if row["head_dim"] == 512 and row["num_seqs"] == 1 and row["max_q"] == 2048:
                need(digest == GLOBAL_KEY, "Original H512 specialization changed")
            specialization = json.dumps([launch["grid"], launch["kwargs"], launch["positional"]], sort_keys=True)
            previous = fallback.setdefault(specialization, digest)
            need(previous == digest, "Observed fallback launch has unstable specialization")
        counts[(row["head_dim"], row["num_seqs"], q_lengths, kv_lengths, row["q"]["shape"][0], row["max_q"], row["max_k"],
                target, compiled["num_stages"], digest)] += 1
    need(list(steps) == list(range(1, len(steps) + 1)) and all(len(step) == 60
         and {row["layer"] for row in step} == set(begin["layers"])
         and Counter(row["head_dim"] for row in step) == {256: 50, 512: 10} for step in steps.values()),
         "The observer does not span every layer of each Prefill forward step")
    scheduled = sum(step[0]["call_metadata"]["q_offsets"][-1] for step in steps.values())
    need(scheduled == CONCURRENCY * INPUT, "Diagnostic producer did not cover all four uncached prompts")
    hist = [{"head_dim": dim, "sequences": ns, "query_lengths": q, "kv_lengths": k, "total_query": total,
             "max_q": mq, "max_k": mk, "target": hit, "num_stages": st, "compiled_hash": digest, "calls": n}
            for (dim, ns, q, k, total, mq, mk, hit, st, digest), n in sorted(counts.items())]
    targets = sum(row["calls"] for row in hist if row["target"])
    windows = sum(row["calls"] for row in hist if row["head_dim"] == 256)
    return {"rank": rank, "steps": len(steps), "scheduled_q_tokens": scheduled, "calls": len(calls),
            "h256_calls": windows, "h256_target_calls": targets, "h256_fallback_calls": windows - targets,
            "h512_calls": len(calls) - windows, "shape_histogram": hist}, fallback


def wave_summary(row):
    data = row["analysis"]
    start = row["wave_start_ns"]
    order = {field: [{"slot": slot, "after_wave_start_ms": (clock - start) / 1e6} for clock, slot in data[field]]
             for field in ("handoff_order", "first_token_order", "response_end_order")}
    requests = [{**{k: v for k, v in item.items() if k != "itl_ms"}, "itl_ms": percentiles(item["itl_ms"] or [])}
                for item in data["requests"]]
    fields = {k: v for k, v in data.items() if k not in (*order, "requests")}
    started = [r["start_ns"] for r in requests]
    intervals = sorted((item["response"]["chunk_arrivals"][0][0], item["response"]["chunk_arrivals"][-1][0])
                       for item in row["requests"])
    gaps = [(b[0] - a[1]) / 1e6 for a, b in zip(intervals, intervals[1:])]
    return {**fields, **order, "requests": requests, "request_start_spread_ms": (max(started) - min(started)) / 1e6,
            "successive_output_gaps_ms": gaps}


def launch_settings(run):
    settings = {}
    for role, devices in (("prefill", "0,1"), ("decode", "2,3")):
        lines = raw(run / role / "command.sh").decode().splitlines()
        binding, = [shlex.split(line)[1] for line in lines if line.startswith("export CUDA_VISIBLE_DEVICES=")]
        command, = [shlex.split(line) for line in lines if line.startswith("exec ")]
        flags = {"--tensor-parallel-size": "2", "--dtype": "bfloat16", "--attention-backend": "TRITON_ATTN",
                 "--max-num-batched-tokens": "2048", "--max-num-seqs": "4", "--kv-cache-memory-bytes": "24696061952"}
        need(binding == f"CUDA_VISIBLE_DEVICES={devices}"
             and all(command[command.index(key) + 1] == value for key, value in flags.items())
             and all(flag in command for flag in ("--enforce-eager", "--enable-chunked-prefill", "--enable-prefix-caching")),
             "Deployment binding or flags differ from the fixed 2P2D configuration")
        settings[role] = {"devices": devices, "command": command}
    return settings


def summarize(root):
    manifest = root / "sha256.json"
    if manifest.exists():
        for name, info in json.loads(manifest.read_bytes()).items():
            item = (root / name).resolve()
            need(item.is_relative_to(root.resolve()), "Bad manifest path")
            data = item.read_bytes()
            need(len(data) == info["bytes"] and hashlib.sha256(data).hexdigest() == info["sha256"], f"Modified evidence: {name}")
    runs = {name: root / name for name in ARMS}
    workloads = {name: record(run, "workload.json") for name, run in runs.items()}
    docs = {name: record(run, "natural-input.json") for name, run in runs.items()}
    need(workloads["baseline"]["vocabulary"] == workloads["stage1"]["vocabulary"] and docs["baseline"] == docs["stage1"],
         "Tokenizer or frozen natural input changed")
    for arm, workload in workloads.items():
        need(workload["arm"] == arm and (workload["inputs"], workload["outputs"], workload["concurrency"])
             == (INPUT, OUTPUT, CONCURRENCY), "Different formal workload")
    waves = {arm: {name: wave_from_disk(run, name, workloads[arm]["vocabulary"], docs[arm]["samples"]) for name in NAMES}
             for arm, run in runs.items()}
    pairs = {name: token_pair(waves["baseline"][name], waves["stage1"][name]) for name in NAMES}
    salts = [r["payload_without_prompt"]["cache_salt"] for arm in ARMS for name in NAMES for r in waves[arm][name]["requests"]]
    need(len(salts) == len(set(salts)), "A cache salt was reused")
    bytes_match = {name: waves["baseline"][name]["analysis"]["bytes_by_rank"] == waves["stage1"][name]["analysis"]["bytes_by_rank"]
                   for name in NAMES}
    unshared_bytes_match = {}
    for name in NAMES:
        left, right = [waves[arm][name]["analysis"]["requests"] for arm in ARMS]
        unshared_bytes_match[name] = [a["unshared_bytes_by_rank"] == b["unshared_bytes_by_rank"]
                                      if "unshared_bytes_by_rank" in a and "unshared_bytes_by_rank" in b else None
                                      for a, b in zip(left, right, strict=True)]
    semantic = {arm: record(run, "semantic.json")["response"]["choices"][0]["message"]["content"] for arm, run in runs.items()}
    source = {arm: source_proof(run, arm) for arm, run in runs.items()}
    kv = {arm: capacity(run) for arm, run in runs.items()}
    settings = {arm: launch_settings(run) for arm, run in runs.items()}
    need(source["baseline"]["kv_consumer"] == source["stage1"]["kv_consumer"] and kv["baseline"] == kv["stage1"]
         and settings["baseline"] == settings["stage1"], "Runtime flags, Decode module or fixed KV capacity changed")
    trace = {arm: [rank_trace(run, rank, arm) for rank in (0, 1)] for arm, run in runs.items()}
    common = []
    for rank in (0, 1):
        a, b = [trace[arm][rank][1] for arm in ARMS]
        common.append(len(a.keys() & b.keys()))
        need(all(a[key] == b[key] for key in a.keys() & b.keys()), "A paired fallback specialization changed")
    for arm in ARMS:
        left, right = [entry[0] for entry in trace[arm]]
        need(left["shape_histogram"] == right["shape_histogram"], "Producer rank diagnostic geometries differed")

    measured = {arm: [waves[arm][n]["analysis"] for n in ROUND_NAMES[1:]] for arm in ARMS}
    keys = ("max_ttft_ms", "last_first_token_ms", "last_handoff_ms", "wave_ms", "output_tokens_per_s", "launch_span_ms")
    stats = {}
    for arm, group in measured.items():
        rows = [item for w in group for item in w["requests"]]
        spreads = [max(r["start_ns"] for r in w["requests"]) - min(r["start_ns"] for r in w["requests"]) for w in group]
        gaps = [gap for name in ROUND_NAMES[1:] for gap in wave_summary(waves[arm][name])["successive_output_gaps_ms"]]
        stats[arm] = {**{key: median(w[key] for w in group) for key in keys},
                      "max_launch_span_ms": max(w["launch_span_ms"] for w in group),
                      "max_request_start_spread_ms": max(spreads) / 1e6,
                      "successive_output_gap_range_ms": [min(gaps), max(gaps)],
                      "request_ttft_ms": percentiles([r["ttft_ms"] for r in rows]),
                      "request_tpot_ms": percentiles([r["tpot_ms"] for r in rows]),
                      "request_e2e_ms": percentiles([r["e2e_ms"] for r in rows]),
                      "itl_ms": percentiles([i for r in rows for i in r["itl_ms"] or []]),
                      "single_token_chunk_requests": sum(r["itl_ms"] is not None for r in rows),
                      "producer_event_ms": percentiles([event["duration_s"] * 1000 for n in ROUND_NAMES[1:]
                                                        for event in waves[arm][n]["connector_events"]])}
    paired = list(zip(measured["baseline"], measured["stage1"], strict=True))
    changes = {key: 100 * (stats["stage1"][key] / stats["baseline"][key] - 1) for key in keys}
    gates = {"all_paired_max_ttft_improve": all(b["max_ttft_ms"] < a["max_ttft_ms"] for a, b in paired),
             "median_max_ttft_reduction_at_least_5_percent": changes["max_ttft_ms"] <= -5,
             "all_paired_last_handoffs_earlier": all(b["last_handoff_ms"] < a["last_handoff_ms"] for a, b in paired),
             "median_wave_no_regression": changes["wave_ms"] <= 0,
             "paired_wave_bytes_match": all(bytes_match.values()) and all(match is not False
                 for wave in unshared_bytes_match.values() for match in wave),
             "all_paired_outputs_and_finishes_match": all(p["output_ids_match"] and p["finish_match"]
                                                          for wave in pairs.values() for p in wave),
             "semantic_42_both_arms": all(re.fullmatch(r"\s*42[.!]?\s*", t or "") for t in semantic.values()),
             "target_calls_on_both_ranks": all(row[0]["h256_target_calls"] > 0 for rows in trace.values() for row in rows)}
    return {"accepted": all(gates.values()), "gates": gates, "measured_request_pairs": 12,
            "warmup_request_pairs": 4, "natural_request_pairs": 4, "diagnostic_request_pairs": 4,
            "medians": stats, "median_change_pct": changes, "token_pairs": pairs,
            "waves": {name: {arm: wave_summary(waves[arm][name]) for arm in ARMS} for name in NAMES},
            "bytes_match_by_wave": bytes_match, "unshared_bytes_match_by_slot": unshared_bytes_match,
            "semantic": semantic, "natural_inputs": docs["baseline"],
            "kv_capacity_tokens": kv, "source_proof": source, "fixed_launch_settings": settings["baseline"],
            "common_fallback_specializations_by_rank": common,
            "producer_trace": {arm: [row[0] for row in trace[arm]] for arm in ARMS}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Recompute the four-request Mooncake Prefill A/B")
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
