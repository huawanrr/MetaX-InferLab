"""Isolate eager submission and graph replay on one torch-MACA device."""
import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

import torch


SHAPE = (64, 1024)


def chain(x, scale, bias):
    return torch.relu(x * scale + bias) + x


def memory():
    free, total = torch.cuda.mem_get_info()
    return {
        "allocated_bytes": torch.cuda.memory_allocated(),
        "reserved_bytes": torch.cuda.memory_reserved(),
        "free_device_bytes": free,
        "total_device_bytes": total,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def measure(action, batch, start, end):
    torch.cuda.synchronize()
    start.record()
    begin = time.perf_counter_ns()
    for _ in range(batch):
        action()
    submitted = time.perf_counter_ns()
    end.record()
    end.synchronize()
    finished = time.perf_counter_ns()
    return {
        "cpu_submit_us_per_call": (submitted - begin) / (batch * 1000),
        "device_interval_us_per_call": start.elapsed_time(end) * 1000 / batch,
        "wall_to_completion_us_per_call": (finished - begin) / (batch * 1000),
    }


def check(x, scale, bias, graph, graph_output, inputs):
    results = []
    for cpu_input in inputs:
        x.copy_(cpu_input)
        expected = chain(x, scale, bias)
        graph.replay()
        observed = graph_output.cpu()
        eager = expected.cpu()
        result = {
            "equal": torch.equal(eager, observed),
            "finite": bool(observed.isfinite().all()),
            "max_abs_error": (observed.float() - eager.float()).abs().max().item(),
            "output_sha256": hashlib.sha256(observed.view(torch.uint8).numpy()).hexdigest(),
        }
        results.append(result)
    if any(not r["equal"] or not r["finite"] for r in results):
        raise RuntimeError(f"Graph replay produced inconsistent results: {results}")
    if results[0]["output_sha256"] == results[1]["output_sha256"]:
        raise RuntimeError("Changing the contents of the static input had no effect")
    x.copy_(inputs[0])
    return results


@torch.inference_mode()
def run(rounds, batch):
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select one GPU with CUDA_VISIBLE_DEVICES")
    generator = torch.Generator().manual_seed(20261128)
    inputs = [torch.randn(SHAPE, generator=generator).bfloat16() for _ in range(2)]
    x = inputs[0].cuda()
    scale = torch.randn((SHAPE[1],), generator=generator).bfloat16().cuda()
    bias = torch.randn((SHAPE[1],), generator=generator).bfloat16().cuda()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def eager():
        return chain(x, scale, bias)

    # Warm the same shapes and operators on the capture stream.
    with torch.cuda.stream(stream):
        for _ in range(10):
            eager()
    stream.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before = memory()
    started = time.perf_counter_ns()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        graph_output = eager()
    torch.cuda.synchronize()
    capture_ms = (time.perf_counter_ns() - started) / 1e6
    captured = memory()

    started = time.perf_counter_ns()
    graph.replay()
    torch.cuda.synchronize()
    first_replay_ms = (time.perf_counter_ns() - started) / 1e6
    replayed = memory()
    correctness = check(x, scale, bias, graph, graph_output, inputs)
    actions = {"eager": eager, "graph": graph.replay}
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for action in actions.values():
        measure(action, batch, start, end)
    samples = []
    for i in range(rounds):
        order = ["eager", "graph"] if i % 2 == 0 else ["graph", "eager"]
        for mode in order:
            samples.append({"round": i + 1, "mode": mode, **measure(actions[mode], batch, start, end)})
    fields = ["cpu_submit_us_per_call", "device_interval_us_per_call", "wall_to_completion_us_per_call"]
    summary = {
        mode: {key: statistics.median(s[key] for s in samples if s["mode"] == mode) for key in fields}
        for mode in actions
    }
    return {
        "utc": datetime.now(timezone.utc).isoformat(),
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(),
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "shape": SHAPE,
        "dtype": "bfloat16",
        "ops": ["mul (channel scale)", "add (channel bias)", "relu", "add (residual)"],
        "rounds": rounds, "calls_per_sample": batch, "warmup_calls_per_mode": batch,
        "capture_wall_ms": capture_ms, "first_replay_wall_ms": first_replay_ms,
        "memory": {"before_capture": before, "after_capture": captured, "after_first_replay": replayed},
        "correctness": correctness, "p50": summary, "samples": samples,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.rounds, args.batch) < 1:
        parser.error("--rounds and --batch must be positive")
    if args.output.exists():
        parser.error("Choose a new output file")
    result = run(args.rounds, args.batch)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, ensure_ascii=False, indent=2)
        out.write("\n")
    print(json.dumps(result["p50"], indent=2))
