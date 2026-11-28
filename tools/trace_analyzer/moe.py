"""Attribute named MoE kernels in a Kineto Chrome trace, one worker at a time."""

import argparse
import collections
import gzip
import hashlib
import json
import re
from pathlib import Path


STAGES = ("router_topk", "expert_gemm", "dispatch_layout", "dispatch_notify", "dispatch",
          "combine_notify", "combine", "token_permutation", "expert_weighted_sum",
          "shared_expert", "unattributed")
HOST_CATEGORIES = {"cpu_op", "user_annotation", "python_function", "cuda_runtime", "cuda_driver"}


def events(path):
    """Read one event at a time so even a multi-GB compressed trace is usable."""
    opener = gzip.open if path.suffix == ".gz" else open
    decoder = json.JSONDecoder()
    with opener(path, "rt", encoding="utf-8") as stream:
        buf = ""
        while not (match := re.search(r'"traceEvents"\s*:\s*\[', buf)):
            chunk = stream.read(65536)
            if not chunk:
                raise ValueError("Missing traceEvents array")
            buf = buf[-48:] + chunk
        buf = buf[match.end():]
        while True:
            buf = buf.lstrip(" \n\r\t,")
            if buf.startswith("]"):
                return
            try:
                event, end = decoder.raw_decode(buf)
            except json.JSONDecodeError as error:
                chunk = stream.read(65536)
                if not chunk:
                    raise ValueError("Truncated trace event") from error
                buf += chunk
                continue
            yield event
            buf = buf[end:]


def stage_for(name):
    key = name.lower()
    if "shared_expert" in key or "sharedexpert" in key:
        return "shared_expert"
    if any(s in key for s in ("gemma4_routing", "gemma4_fused_routing", "router_gemm",
                              "topk_softmax", "topk_sigmoid", "moe_fused_gate")):
        return "router_topk"
    if "deep_ep" in key or "deepep" in key:
        if "get_dispatch_layout" in key:
            return "dispatch_layout"
        if "notify_dispatch" in key:
            return "dispatch_notify"
        if "notify_combine" in key:
            return "combine_notify"
        if re.search(r"(?:^|::|[._])(?:cached_)?(?:notify_)?dispatch(?:<|\(|$|\b)", key):
            return "dispatch"
        if re.search(r"(?:^|::|[._])(?:cached_)?(?:notify_)?combine(?:<|\(|$|\b)", key):
            return "combine"
    if any(s in key for s in ("moe_align_block_size", "expert_permute", "moe_permute",
                              "moe_unpermute", "moe_sorting")):
        return "token_permutation"
    if any(s in key for s in ("fused_moe_kernel", "moe_grouped_gemm", "expert_gemm",
                              "moe_group_gemm", "macagemmmoe<")):
        return "expert_gemm"
    if "moe_sum_vec_kernel" in key:
        return "expert_weighted_sum"
    return "unattributed"


def union_us(intervals):
    total = 0
    last = None
    for start, end in sorted(intervals):
        if last is None or start > last:
            total += end - start
        elif end > last:
            total += end - last
        last = max(end, last) if last is not None else end
    return total


def describe(path, compact_stream=None):
    kernels = []
    execution_ranges = collections.defaultdict(list)
    named_host = collections.defaultdict(set)
    host_names = collections.defaultdict(lambda: [0, 0.0])
    categories = collections.Counter()
    transfers = collections.Counter()
    for e in events(path):
        if e.get("ph") != "X" or "dur" not in e:
            continue
        cat, name = e.get("cat", ""), e.get("name", "")
        categories[cat] += 1
        args = e.get("args", {})
        device = args.get("device")
        stream_id = args.get("stream")
        if cat == "gpu_user_annotation":
            device = args.get("device", e.get("pid"))
            stream_id = args.get("stream", e.get("tid"))
            if re.fullmatch(r"execute_context_\d+\(\d+\)_generation_\d+\(\d+\)", name):
                execution_ranges[device, stream_id].append((e["ts"], e["ts"] + e["dur"], name))
        if compact_stream is not None:
            # Launch fields support follow-up analyses without input values, machine IDs or paths.
            allowed = ("External id", "device", "stream", "correlation", "Input Dims",
                       "grid", "block", "registers per thread", "shared memory")
            item = {k: e[k] for k in ("cat", "ph", "name", "ts", "dur") if k in e}
            item["args"] = {k: args[k] for k in allowed if k in args}
            if cat == "gpu_user_annotation":
                item["args"].update(device=device, stream=stream_id)
            compact_stream.write(json.dumps(item, separators=(",", ":")) + ",\n")
        external_id = args.get("External id")
        if cat == "kernel":
            kernels.append((args.get("device", "unspecified"), stream_id, name,
                            float(e["ts"]), float(e["dur"]), external_id))
        elif cat in {"gpu_memcpy", "gpu_memset"}:
            transfers[cat] += 1
        elif cat in HOST_CATEGORIES:
            stage = stage_for(name)
            if stage != "unattributed":
                row = host_names[(stage, name)]
                row[0] += 1
                row[1] += e["dur"]
                if cat in {"cpu_op", "user_annotation"} and external_id is not None:
                    named_host[external_id].add(stage)

    devices = collections.defaultdict(lambda: collections.defaultdict(list))
    symbols = collections.defaultdict(lambda: [0, 0.0])
    per_execution = collections.defaultdict(lambda: [0, 0.0])
    for device, stream_id, name, start, duration, external_id in kernels:
        stage, evidence = stage_for(name), "kernel_symbol"
        if stage == "unattributed":
            stages = named_host.get(external_id, set())
            stage = next(iter(stages)) if len(stages) == 1 else "unattributed"
            evidence = "matching_external_id" if len(stages) == 1 else "none"
        devices[device][stage].append((start, start + duration))
        scopes = {scope for lo, hi, scope in execution_ranges.get((device, stream_id), [])
                  if lo <= start and start + duration <= hi}
        scope_name = next(iter(scopes)) if len(scopes) == 1 else "outside_unique_annotation"
        execution = per_execution[device, scope_name, stage]
        execution[0] += 1
        execution[1] += duration
        row = symbols[(device, stage, evidence, name)]
        row[0] += 1
        row[1] += duration

    rows = []
    for device, groups in devices.items():
        all_intervals = [i for intervals in groups.values() for i in intervals]
        active = union_us(all_intervals)
        result = {"device": device, "kernel_count": len(all_intervals), "kernel_active_union_us": active,
                  "kernel_span_us": max(e for _, e in all_intervals) - min(s for s, _ in all_intervals),
                  "stages": {}}
        for stage in STAGES:
            intervals = groups.get(stage, [])
            covered = union_us(intervals)
            result["stages"][stage] = {"count": len(intervals),
                                        "summed_kernel_us": sum(e - s for s, e in intervals),
                                        "union_us": covered,
                                        "fraction_of_kernel_active_union": covered / active if active else None}
        expert = groups.get("expert_gemm", [])
        overlap = result["communication_expert_overlap"] = {}
        for label, stages in (("data", ("dispatch", "combine")),
                              ("data_and_notifications", ("dispatch", "combine", "dispatch_notify", "combine_notify"))):
            comm = [interval for stage in stages for interval in groups.get(stage, [])]
            comm_us = union_us(comm)
            overlap_us = max(0.0, comm_us + union_us(expert) - union_us(comm + expert))
            overlap[label] = {"comm_union_us": comm_us, "overlap_us": overlap_us,
                              "fraction_of_communication_overlapped": overlap_us / comm_us if comm_us else None}
        rows.append(result)
    return {"complete_events_by_category": dict(categories), "device_copy_events": dict(transfers),
            "devices": rows, "kernel_work_by_gpu_annotation": [
                {"device": d, "scope": scope, "stage": stage, "count": row[0], "summed_kernel_us": row[1]}
                for (d, scope, stage), row in sorted(per_execution.items())],
            "host_named_events": [
                {"stage": s, "name": n, "count": v[0], "inclusive_host_us": v[1]}
                for (s, n), v in sorted(host_names.items())],
            "kernel_symbols": [
                {"device": d, "stage": s, "evidence": how, "name": n,
                 "count": v[0], "summed_kernel_us": v[1]}
                for (d, s, how, n), v in sorted(symbols.items(), key=lambda entry: -entry[1][1])]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", help="TRACE.json[.gz] or explicitly labelled RANK=TRACE.json[.gz]")
    parser.add_argument("-o", "--output", required=True, type=Path)
    parser.add_argument("--compact-dir", type=Path,
                        help="Retain complete event durations and launch metadata in compact per-worker traces.")
    args = parser.parse_args()
    result = {}
    for i, spec in enumerate(args.traces):
        label, sep, path = spec.partition("=")
        if not sep:
            label, path = f"worker_file_{i}", spec
        if label in result:
            parser.error(f"Duplicate trace label {label!r}")
        source = Path(path)
        if args.compact_dir:
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", label):
                parser.error("Compact files require an alphanumeric worker label")
            args.compact_dir.mkdir(parents=True, exist_ok=True)
            with gzip.open(args.compact_dir / f"{label}.json.gz", "wt", encoding="utf-8") as out:
                out.write('{"traceEvents":[\n')
                result[label] = describe(source, out)
                # Empty metadata event terminates a streaming JSON array without buffering it.
                out.write('{"ph":"M","name":"end_of_export","args":{}}]}\n')
        else:
            result[label] = describe(source)
        with source.open("rb") as file:
            digest = hashlib.sha256()
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)
            result[label]["source_sha256"] = digest.hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
