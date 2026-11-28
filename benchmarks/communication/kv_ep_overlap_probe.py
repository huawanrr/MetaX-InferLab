"""Measure same-node Mooncake TCP writes alongside two independent EP2 groups.

From the repository root:
  torchrun --standalone --nproc-per-node=4 benchmarks/communication/kv_ep_overlap_probe.py \
    --output results/reruns/overlap/run1.json

Use an outer timeout for the torchrun job. Four additional local processes own
the registered GPU buffers in every condition, so synchronous Python bindings
cannot serialize the two APIs through a shared GIL. This measures overlap of
host calls on synthetic buffers, without a model, expert GEMMs or bus counters.
"""

import argparse
import ctypes
import json
import multiprocessing
import os
from pathlib import Path
import signal
import statistics
import time
import traceback

import torch
import torch.distributed as dist

from collective_probe import write_report
from deepep_probe import check, fixture


MODES = ("kv_only", "ep_only", "both")


def wait_until(target_ns):
    delay = (target_ns - time.perf_counter_ns()) / 1e9
    if delay > 0:
        time.sleep(delay)


def kv_child(pipe, parent_pid, rank, size):
    try:
        # torchrun may be killed by the outer timeout while a native call is stuck.
        if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "prctl(PR_SET_PDEATHSIG)")
        if os.getppid() != parent_pid:
            return
        from mooncake.engine import TransferEngine

        torch.cuda.set_device(rank)
        dev = torch.device("cuda", rank)
        engine = TransferEngine()
        if engine.initialize("127.0.0.1", "P2PHANDSHAKE", "tcp", "") != 0:
            raise RuntimeError("Mooncake TCP initialization failed")
        torch.cuda.set_device(rank)
        region = torch.empty(size, device=dev, dtype=torch.uint8)
        address = region.data_ptr()
        if engine.batch_register_memory([address], [size]) != 0:
            raise RuntimeError("Mooncake GPU memory registration failed")
        # A position-dependent pattern on every page, distinct for the two links.
        page = torch.arange(size // 4096, device=dev, dtype=torch.int32)[:, None]
        column = torch.arange(4096, device=dev, dtype=torch.int32)
        pattern = ((page * 37 + page // 251 + column + (rank % 2) * 59) % 251).byte().reshape(-1)
        port = int(engine.get_rpc_port())
        if not 0 < port < 65536:
            raise RuntimeError(f"Invalid dynamic RPC port {port}")
        pipe.send(("ok", {"port": port, "address": address}))
        while True:
            cmd, arg = pipe.recv()
            if cmd == "stop":
                break
            if cmd == "prepare":
                expected = pattern.bitwise_xor(arg % 256)
                if rank < 2:
                    region.copy_(expected)
                else:
                    region.fill_(255)
                torch.cuda.synchronize(dev)
                result = None
            elif cmd == "write":
                target_ns, peer = arg
                wait_until(target_ns)
                session = f"127.0.0.1:{peer['port']}"
                start = time.perf_counter_ns()
                status = engine.batch_transfer_sync_write(session, [address], [peer["address"]], [size])
                end = time.perf_counter_ns()
                if status != 0:
                    raise RuntimeError(f"Mooncake {rank}->{rank + 2} write returned {status}")
                result = (start, end)
            elif cmd == "check":
                if not torch.equal(region, expected):
                    raise ValueError(f"Invalid {size}-byte payload at destination rank {rank}")
                result = True
            else:
                raise ValueError(f"Unknown KV command {cmd}")
            pipe.send(("ok", result))
        del engine  # release registrations while the backing tensor is still alive
    except BaseException:
        pipe.send(("error", traceback.format_exc()))
    finally:
        pipe.close()


def receive(pipe):
    status, result = pipe.recv()
    if status != "ok":
        raise RuntimeError(result)
    return result


def ep_cycle(buffer, f, experts):
    layout = buffer.get_dispatch_layout(f["idx"], experts)
    received, _, _, counts, handle, _ = buffer.dispatch(
        f["x"], num_tokens_per_rank=layout[0], num_tokens_per_rdma_rank=layout[1],
        num_tokens_per_expert=layout[2], is_token_in_rank=layout[3], topk_idx=f["idx"],
        topk_weights=f["weights"], expert_alignment=1)
    combined, _, _ = buffer.combine(received, handle)
    return layout, received, counts, combined


def gather(value):
    values = [None] * 4
    dist.all_gather_object(values, value)
    return values


def measure(mode, serial, rank, pipe, peers, ep, steps, device):
    pipe.send(("prepare", serial))
    receive(pipe)
    dist.barrier()  # CPU/Gloo synchronization stays outside measured API calls.
    target = [time.perf_counter_ns() + 25_000_000 if rank == 0 else 0]
    dist.broadcast_object_list(target, src=0)
    do_kv = mode != "ep_only"
    do_ep = mode != "kv_only"
    if do_kv and rank < 2:
        pipe.send(("write", (target[0], peers[rank + 2])))
    local = {"rank": rank, "kv_ns": None, "ep_ns": None}
    if do_ep:
        wait_until(target[0])
        start = time.perf_counter_ns()
        outputs = [ep_cycle(*ep) for _ in range(steps)]
        torch.cuda.synchronize(device)
        local["ep_ns"] = (start, time.perf_counter_ns())
    if do_kv and rank < 2:
        local["kv_ns"] = receive(pipe)
    dist.barrier()  # all senders and EP groups are done before any GPU value checks
    if do_kv and rank >= 2:
        pipe.send(("check", None))
        receive(pipe)
    if do_ep:
        for result in outputs:
            check(ep[1], *result)
    return gather(local)


def timings(windows):
    kv = [w["kv_ns"] for w in windows if w["kv_ns"]]
    ep = [w["ep_ns"] for w in windows if w["ep_ns"]]
    all_calls = kv + ep
    result = {"span_us": (max(w[1] for w in all_calls) - min(w[0] for w in all_calls)) / 1000}
    for name, spans in (("kv", kv), ("ep", ep)):
        if spans:
            result[name + "_max_rank_us"] = max(end - start for start, end in spans) / 1000
    if kv and ep:
        def intersection(calls):
            return max(0, min(end for _, end in calls) - max(start for start, _ in calls)) / 1000
        result["all_six_calls_common_us"] = intersection(all_calls)
        result["link_and_both_endpoints_ep_common_us"] = [
            intersection([kv[i], ep[i], ep[i + 2]]) for i in range(2)]
    return result


def summarize(samples):
    medians = {}
    for mode in MODES:
        rows = [s["timings"] for s in samples if s["mode"] == mode and not s["warmup"]]
        medians[mode] = {key: statistics.median(row[key] for row in rows)
                         for key in ("span_us", "kv_max_rank_us", "ep_max_rank_us") if key in rows[0]}
    concurrent = [s["timings"]["all_six_calls_common_us"] for s in samples
                  if s["mode"] == "both" and not s["warmup"]]
    result = {"median_us": medians, "concurrent_samples": len(concurrent),
              "with_all_six_calls_overlapping": sum(us > 0 for us in concurrent)}
    if all(us > 0 for us in concurrent):
        result["concurrent_to_isolated_median_duration"] = {
            op: medians["both"][op + "_max_rank_us"] / medians[op + "_only"][op + "_max_rank_us"]
            for op in ("kv", "ep")}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, default=Path("/data/models/gemma-4-26B-A4B-it/config.json"))
    parser.add_argument("--kv-mib", type=int, choices=[8, 16, 32], default=16)
    parser.add_argument("--tokens", type=int, default=128, help="Input tokens per EP rank")
    parser.add_argument("--ep-steps", type=int, default=4, help="EP layout/dispatch/combine cycles per sample")
    parser.add_argument("--buffer-mib", type=int, default=512, help="DeepEP buffer per rank")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--samples", type=int, default=3, help="Measured samples per mode per round")
    parser.add_argument("--warmups", type=int, default=1, help="Warmups per mode per round")
    args = parser.parse_args()
    rank = int(os.environ["RANK"])
    if (int(os.environ["WORLD_SIZE"]) != 4 or int(os.environ["LOCAL_WORLD_SIZE"]) != 4
            or rank != int(os.environ["LOCAL_RANK"]) or not 1 <= args.tokens <= 32768
            or min(args.samples, args.rounds, args.warmups, args.ep_steps, args.buffer_mib) < 1):
        parser.error("Requires four local ranks, positive counts, and 1..32768 tokens per rank")
    device = torch.device("cuda", rank)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    evidence = args.output.with_name(args.output.name + ".ranks")
    dist.init_process_group("gloo")
    if rank == 0:
        if args.output.exists():
            raise FileExistsError(args.output)
        evidence.mkdir()
    dist.barrier()
    stage = evidence / f"rank{rank}.json"
    progress = {"rank": rank, "phase": "initializing GPU communication"}
    write_report(stage, progress)
    ctx = multiprocessing.get_context("spawn")
    pipe, other = ctx.Pipe()
    child = ctx.Process(target=kv_child, args=(other, os.getpid(), rank, args.kv_mib * 1024**2))
    child.start()
    other.close()
    try:
        from deep_ep import Buffer

        config = json.loads(args.model_config.read_text(encoding="utf-8"))["text_config"]
        hidden, experts, topk = (config[k] for k in ("hidden_size", "num_experts", "top_k_experts"))
        if experts % 2 or not 2 <= topk <= experts or hidden < 3:
            raise ValueError("Model shape is incompatible with the two-destination EP fixture")
        torch.cuda.set_device(device)
        peers = gather(receive(pipe))
        if len({p["port"] for p in peers}) != 4:
            raise RuntimeError("Expected four unique loopback RPC sessions")
        groups = [dist.new_group(ranks, backend="nccl") for ranks in ([0, 1], [2, 3])]
        buffer = Buffer(groups[rank // 2], num_nvl_bytes=args.buffer_mib * 1024**2,
                        num_rdma_bytes=0, low_latency_mode=False)
        if buffer.runtime.get_num_rdma_ranks() != 1:
            raise RuntimeError("Expected DeepEP intranode execution")
        inputs = fixture(args.tokens, hidden, experts, topk, rank % 2, 2, "balanced", device)
        torch.cuda.synchronize(device)
        report = {
            "settings": {**vars(args), "output": str(args.output), "model_config": str(args.model_config)},
            "hidden": hidden, "experts": experts, "top_k": topk, "ep_groups": [[0, 1], [2, 3]],
            "kv_links": [[0, 2], [1, 3]], "kv_bytes_per_link": args.kv_mib * 1024**2,
            "kv_protocol": "TCP P2PHANDSHAKE on loopback, one synchronous descriptor per sender",
            "ep_fixture": "balanced BF16 layout/dispatch/identity expert/combine; each token visits both ranks",
            "timing": "same-host perf_counter_ns; synchronous KV calls and EP cycles through device synchronization",
            "scope": "synthetic GPU payloads, separate local KV contexts; no service throughput or physical bus counters",
            "completed": False, "samples": []}
        if rank == 0:
            write_report(args.output, report)
        for repeat in range(args.rounds):
            for iteration in range(-args.warmups, args.samples):
                serial = repeat * (args.samples + args.warmups) + iteration + args.warmups
                offset = serial % len(MODES)
                for mode in MODES[offset:] + MODES[:offset]:
                    progress = {"rank": rank, "phase": "measuring", "mode": mode, "round": repeat + 1,
                                "iteration": iteration, "warmup": iteration < 0}
                    write_report(stage, progress)
                    windows = measure(mode, serial, rank, pipe, peers, (buffer, inputs, experts),
                                      args.ep_steps, device)
                    if rank == 0:
                        report["samples"].append({
                            "mode": mode, "round": repeat + 1, "iteration": iteration, "warmup": iteration < 0,
                            "validated": True, "rank_windows": windows, "timings": timings(windows)})
                        write_report(args.output, report)
        if rank == 0:
            report["summary"] = summarize(report["samples"])
            report["completed"] = True
            write_report(args.output, report)
            print(json.dumps(report["summary"]), flush=True)
        pipe.send(("stop", None))
        child.join(5)
        del buffer
        dist.destroy_process_group(groups[rank // 2])
        write_report(stage, {"rank": rank, "phase": "completed"})
    except BaseException:
        write_report(stage, {**progress, "phase": "failed", "traceback": traceback.format_exc()})
        raise
    finally:
        pipe.close()
        if child.is_alive():
            child.kill()
        child.join()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
