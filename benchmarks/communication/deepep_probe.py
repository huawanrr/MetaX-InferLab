"""Time the installed MetaX DeepEP intranode BF16 layout, dispatch and combine.

From the repository root:
  torchrun --standalone --nproc-per-node=4 benchmarks/communication/deepep_probe.py \
    --output results/reruns/deepep/run1.json

Balanced rotates a destination pair, while hot_rank0 always includes rank 0.
The optional single_rank0 fixture chooses all eight experts on rank 0.
Inputs and routes are synthetic. There is no router or expert GEMM.
"""

import argparse
import importlib.metadata
import json
import os
import statistics
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import torch
import torch.distributed as dist

from collective_probe import percentile, write_report


def routes(ids, pattern, world, experts, topk):
    slots = torch.arange(topk, device=ids.device)
    if pattern == "single_rank0":
        return (ids[:, None] + slots) % (experts // world)
    if pattern == "balanced":
        first = ids % world
        second = (first + 1) % world
    else:
        first = torch.zeros_like(ids)
        second = 1 + ids % (world - 1)
    dest = torch.where(slots % 2 == 0, first[:, None], second[:, None])
    local_count = experts // world
    local = (ids[:, None] // world + slots // 2) % local_count
    return dest * local_count + local


def source_activations(ids, hidden):
    columns = torch.arange(hidden, device=ids.device) % 8
    values = (ids[:, None] % 13 + columns).to(torch.bfloat16)
    # Three base-16 digits preserve unique input IDs exactly in BF16.
    values[:, 0] = ids % 16
    values[:, 1] = ids // 16 % 16
    values[:, 2] = ids // 256
    return values.contiguous()


def fixture(tokens, hidden, experts, topk, rank, world, pattern, device):
    all_ids = torch.arange(tokens * world, device=device)
    all_choices = routes(all_ids, pattern, world, experts, topk)
    local_count = experts // world
    owners = all_choices // local_count
    membership = (owners[:, :, None] == torch.arange(world, device=device)).any(1)
    local_rows = slice(rank * tokens, (rank + 1) * tokens)
    idx = all_choices[local_rows].contiguous()
    inputs = source_activations(all_ids[local_rows], hidden)
    expected_expert_loads = torch.bincount(all_choices.flatten(), minlength=experts)
    return {
        "idx": idx, "weights": torch.full(idx.shape, 1 / topk, device=device, dtype=torch.float32),
        "x": inputs, "local_dest": membership[local_rows],
        "returned": inputs * membership[local_rows].sum(1, keepdim=True),
        "source_ids_received": all_ids[membership[:, rank]],
        "local_expert_loads": expected_expert_loads[rank * local_count:(rank + 1) * local_count].tolist(),
        "global_expert_loads": expected_expert_loads.tolist(),
        "received_per_rank": membership.sum(0).tolist(),
    }


def check(f, layout, received, expert_counts, combined):
    if not torch.equal(layout[3], f["local_dest"]):
        raise ValueError("get_dispatch_layout token-to-rank mask differs from the generated routes")
    if not torch.equal(layout[0], f["local_dest"].sum(0)):
        raise ValueError("get_dispatch_layout token counts by destination disagree with expected counts")
    expected_ids = f["source_ids_received"]
    if list(expert_counts) != f["local_expert_loads"]:
        raise ValueError(f"Wrong received expert counts: {expert_counts} vs {f['local_expert_loads']}")
    if tuple(received.shape) != (expected_ids.numel(), f["x"].shape[1]):
        raise ValueError(f"Bad received shape {tuple(received.shape)}")
    digits = received[:, :3].to(torch.int64)
    ids = digits[:, 0] + 16 * digits[:, 1] + 256 * digits[:, 2]
    if not torch.equal(ids.sort().values, expected_ids):
        raise ValueError("Dispatched activation source IDs differ from expected routes")
    if not torch.equal(received, source_activations(ids, received.shape[1])):
        raise ValueError("Dispatched activation values differ from original input")
    if not torch.equal(combined, f["returned"]):
        raise ValueError("Combined BF16 values differ from the sum of returned destination copies")


def timed(call, device):
    torch.cuda.synchronize(device)
    dist.barrier(device_ids=[device.index])
    start = time.perf_counter_ns()
    result = call()
    torch.cuda.synchronize(device)
    return result, (time.perf_counter_ns() - start) / 1000


def benchmark(buffer, f, args, experts, device, rank):
    measurements = []
    for repeat in range(args.rounds):
        for iteration in range(-args.warmups, args.samples):
            trace = rank == 0 and repeat == 0 and iteration == -args.warmups
            if trace:
                print("entering get_dispatch_layout", flush=True)
            layout, layout_us = timed(lambda: buffer.get_dispatch_layout(f["idx"], experts), device)
            if trace:
                print("entering dispatch", flush=True)
            dispatch, dispatch_us = timed(lambda: buffer.dispatch(
                f["x"], num_tokens_per_rank=layout[0], num_tokens_per_rdma_rank=layout[1],
                num_tokens_per_expert=layout[2], is_token_in_rank=layout[3],
                topk_idx=f["idx"], topk_weights=f["weights"], expert_alignment=1,
            ), device)
            received, _, _, expert_counts, handle, _ = dispatch
            if trace:
                print("entering combine", flush=True)
            combined, combine_us = timed(lambda: buffer.combine(received, handle), device)
            if iteration in (-1, args.samples - 1):
                check(f, layout, received, expert_counts, combined[0])
            if iteration >= 0:
                measurements.append([layout_us, dispatch_us, combine_us])
    maxima = torch.tensor(measurements, device=device, dtype=torch.float32)
    dist.reduce(maxima, dst=0, op=dist.ReduceOp.MAX)
    if rank != 0:
        return {}
    stages = {}
    for label, samples in zip(("layout", "dispatch", "combine"), maxima.T.tolist()):
        rounds = []
        for offset in range(0, len(samples), args.samples):
            one_round = samples[offset:offset + args.samples]
            rounds.append({"p50_us": statistics.median(one_round), "p95_us": percentile(one_round, .95),
                           "max_rank_us_by_sample": one_round})
        stages[label] = {"p50_us": statistics.median(samples), "p95_us": percentile(samples, .95),
                         "rounds": rounds}
    return stages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, default=Path("/data/models/gemma-4-26B-A4B-it/config.json"))
    parser.add_argument("--tokens", nargs="+", type=int, default=[8, 128])
    parser.add_argument("--patterns", nargs="+", choices=["balanced", "hot_rank0", "single_rank0"],
                        default=["balanced", "hot_rank0"])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--buffer-mib", type=int, default=512, help="DeepEP intranode buffer allocation per GPU")
    args = parser.parse_args()
    world, rank = int(os.environ["WORLD_SIZE"]), int(os.environ["RANK"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    config = json.loads(args.model_config.read_text(encoding="utf-8"))["text_config"]
    hidden, experts, topk = (config[key] for key in ("hidden_size", "num_experts", "top_k_experts"))
    if (world not in (2, 4) or experts % world or not 2 <= topk <= experts // world
            or min(args.tokens) < 1 or max(args.tokens) * world > 65536 or hidden < 3):
        parser.error("Expected two or four ranks and a valid BF16 routing fixture")
    if min(args.warmups, args.rounds, args.samples, args.buffer_mib) < 1:
        parser.error("buffer size and benchmark counts must be positive")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    from deep_ep import Buffer

    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(minutes=3))
    report = {
        "started_utc": datetime.now(timezone.utc).isoformat(), "torch": torch.__version__,
        "deep_ep": importlib.metadata.version("deep-ep"), "model_shape_from": str(args.model_config),
        "world_size": world, "hidden": hidden, "experts": experts, "top_k": topk, "dtype": "bfloat16",
        "intranode_buffer_mib_per_rank": args.buffer_mib, "num_sms": Buffer.num_sms,
        "samples_per_round": args.samples, "warmups_per_round": args.warmups, "rounds": args.rounds,
        "timing": "max rank synchronous host microseconds for each isolated stage, fresh dispatch handles",
        "cases": [], "completed": False,
    }
    try:
        if rank == 0:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_report(args.output, report)
            print("initializing DeepEP Buffer", flush=True)
        buffer = Buffer(dist.group.WORLD, num_nvl_bytes=args.buffer_mib * 1024**2,
                        num_rdma_bytes=0, low_latency_mode=False)
        if buffer.runtime.get_num_rdma_ranks() != 1:
            raise RuntimeError("DeepEP selected internode execution for the intranode probe")
        for tokens in args.tokens:
            for pattern in args.patterns:
                f = fixture(tokens, hidden, experts, topk, rank, world, pattern, device)
                if rank == 0:
                    print(f"{tokens} input tokens/rank, route pattern {pattern}", flush=True)
                stages = benchmark(buffer, f, args, experts, device, rank)
                if rank == 0:
                    counts = f["received_per_rank"]
                    case = {
                        "input_tokens_per_rank": tokens, "pattern": pattern, "stages": stages,
                        "source_payload_bytes_per_rank": tokens * hidden * 2,
                        "dispatched_rows_per_destination": counts,
                        "received_activation_bytes_per_rank": [n * hidden * 2 for n in counts],
                        "routed_expert_assignments_global": f["global_expert_loads"],
                        "validated_on_all_ranks": True,
                    }
                    report["cases"].append(case)
                    write_report(args.output, report)
                    print("p50 us", {k: round(v["p50_us"], 1) for k, v in stages.items()}, flush=True)
        dist.barrier(device_ids=[device.index])
        del buffer
        if rank == 0:
            report["completed"] = True
            write_report(args.output, report)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
