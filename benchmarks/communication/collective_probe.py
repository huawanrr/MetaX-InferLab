"""Run on four idle C500s with torchrun --standalone --nproc-per-node=4.

From the repository root:
  torchrun --standalone --nproc-per-node=4 benchmarks/communication/collective_probe.py \
    --output results/reruns/collectives/run1.json

Reports isolated BF16 torch.distributed collectives. A sample is the slowest
rank's host-observed synchronous call in microseconds, including launch and
device synchronization. Process-group setup, input resets, barriers and result
checks are outside timing. Payload bytes describe each rank's input tensor.
Expert routing, DeepEP dispatch/combine and KV transfer are separate workloads.
"""

import argparse
import json
import math
import os
import statistics
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import torch
import torch.distributed as dist


def percentile(values, fraction):
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    low, high = math.floor(index), math.ceil(index)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def buffers(op, ranks, rank, elements, device):
    """Use distinct values for each source, destination and position in a chunk."""
    count = len(ranks)
    index = ranks.index(rank)
    dtype = torch.bfloat16
    if op == "all_reduce":
        base = torch.arange(elements, device=device, dtype=torch.int32) % 8
        source = (base + index + 1).to(dtype)
        expected = (base * count + count * (count + 1) // 2).to(dtype)
    else:
        base = torch.arange(elements // count, device=device, dtype=torch.int32) % 8
        source = torch.stack([base + 8 * (index * count + dest) for dest in range(count)]).to(dtype)
        expected = torch.stack([base + 8 * (src * count + index) for src in range(count)]).to(dtype)
    return source, torch.empty_like(source), expected


def measure(op, group, ranks, rank, device, elements, args):
    source, output, expected = buffers(op, ranks, rank, elements, device)
    elapsed = []
    # Each round gets fresh warmups, including the first collective on this group.
    for _ in range(args.rounds):
        for sample in range(-args.warmups, args.samples):
            if op == "all_reduce":
                output.copy_(source)
            else:
                output.fill_(float("nan"))
            torch.cuda.synchronize(device)
            dist.barrier(group=group, device_ids=[device.index])
            begin = time.perf_counter_ns()
            if op == "all_reduce":
                dist.all_reduce(output, op=dist.ReduceOp.SUM, group=group)
            else:
                dist.all_to_all_single(output, source, group=group)
            torch.cuda.synchronize(device)
            duration_us = (time.perf_counter_ns() - begin) / 1000
            if sample >= 0:
                elapsed.append(duration_us)
            if sample in (-1, args.samples - 1) and not torch.equal(output, expected):
                raise ValueError(f"Invalid {op} output on rank {rank}, group {ranks}")
    return elapsed


def report_case(ranks, op, size_kib, timings, samples):
    rounds = []
    for offset in range(0, len(timings), samples):
        batch = timings[offset:offset + samples]
        rounds.append({"p50_us": statistics.median(batch), "p95_us": percentile(batch, 0.95),
                       "max_rank_us_by_sample": batch})
    return {
        "ranks": ranks, "op": op, "input_bytes_per_rank": size_kib * 1024,
        "output_bytes_per_rank": size_kib * 1024,
        "all_to_all_bytes_per_destination_including_self": (
            size_kib * 1024 // len(ranks) if op == "all_to_all_single" else None
        ),
        "p50_us": statistics.median(timings), "p95_us": percentile(timings, 0.95),
        "rounds": rounds, "correct_on_all_participating_ranks": True,
    }


def write_report(path, report):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes-kib", nargs="+", type=int, default=[256, 1024, 4096])
    parser.add_argument("--groups", nargs="+", default=["0,1,2,3", "0,1", "2,3", "0,2"])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--ops", nargs="+", choices=["all_reduce", "all_to_all_single"],
                        default=["all_reduce", "all_to_all_single"])
    args = parser.parse_args()
    world = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ["RANK"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    groups = [list(map(int, value.split(","))) for value in args.groups]
    for ranks in groups:
        if (len(ranks) < 2 or len(ranks) > 4 or ranks != sorted(set(ranks))
                or min(ranks) < 0 or max(ranks) >= world):
            parser.error(f"Expected 2 to 4 unique, increasing ranks within world size {world}: {ranks}")
        if any(size <= 0 or (size * 512) % len(ranks) for size in args.sizes_kib):
            parser.error(f"Each BF16 input must split evenly across {ranks}")
    if min(args.rounds, args.samples, args.warmups) < 1:
        parser.error("warmups, rounds and samples must be positive")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(minutes=3))
    report = {
        "started_utc": datetime.now(timezone.utc).isoformat(), "torch": torch.__version__,
        "backend": dist.get_backend(), "dtype": "bfloat16", "group_order": groups,
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "world_size": world, "warmups_per_round": args.warmups, "rounds": args.rounds,
        "samples_per_round": args.samples, "sizes_kib_per_rank": args.sizes_kib,
        "operations": args.ops, "measurement": "max across ranks per synchronous call, host microseconds",
        "cases": [], "completed": False,
    }
    if rank == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_report(args.output, report)
    try:
        for ranks in groups:
            group = dist.group.WORLD if ranks == list(range(world)) else dist.new_group(ranks)
            for size in args.sizes_kib:
                for op in args.ops:
                    timings = [0.] * (args.samples * args.rounds)
                    if rank in ranks:
                        timings = measure(op, group, ranks, rank, device, size * 512, args)
                    # This reduction is after the entire case and outside the measurements.
                    maxima = torch.tensor(timings, dtype=torch.float32, device=device)
                    dist.reduce(maxima, dst=0, op=dist.ReduceOp.MAX)
                    if rank == 0:
                        case = report_case(ranks, op, size, maxima.tolist(), args.samples)
                        report["cases"].append(case)
                        write_report(args.output, report)
                        print(f"{ranks} {op} {size} KiB/rank  p50 {case['p50_us']:.1f} us  "
                              f"p95 {case['p95_us']:.1f} us", flush=True)
            dist.barrier(device_ids=[device.index])
            if rank in ranks and group != dist.group.WORLD:
                dist.destroy_process_group(group)
        if rank == 0:
            report["completed"] = True
            write_report(args.output, report)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
