"""Measure official MACA operators with a CPU FP32 oracle and per-kernel trace."""

import argparse
import ctypes
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import math
import os
import random
import statistics
import tempfile
from pathlib import Path

import torch


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def data(*shape):
    return torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)


def rms_case(rows, tilelang_enabled):
    from mcoplib.op import rms_norm

    hidden = 2816
    x = data(rows, hidden)
    w = data(hidden)
    expected = x.float() * (x.float().square().mean(1, keepdim=True) + 1e-6).rsqrt() * w.float()
    x, w = x.cuda(), w.cuda()
    out = torch.empty_like(x)
    methods = {"mcoplib": lambda: rms_norm(out, x, w, 1e-6, None, None, False)}
    if tilelang_enabled:
        from rmsnorm.tilelang_rms import build_rms

        for threads in (128, 256):
            kernel = build_rms(rows, hidden, threads)
            methods[f"tilelang_{threads}"] = lambda op=kernel: op(x, w, out)
    shape = dict(rows=rows, hidden=hidden, epsilon=1e-6,
                 minimum_bytes=2 * (2 * rows * hidden + hidden))
    return methods, expected, out, shape


def gmm_case(rows_per_expert):
    from mcoplib.sgl_grouped_gemm_cuda import gmm

    experts, hidden, intermediate = 8, 2816, 704
    x = data(experts * rows_per_expert, hidden)
    weight = (data(experts, intermediate, hidden).float() / math.sqrt(hidden)).to(torch.bfloat16)
    expected = torch.cat([a.float() @ b.float().T for a, b in zip(x.split(rows_per_expert), weight)])
    x = x.cuda()
    nk = weight.cuda()
    kn = nk.transpose(1, 2).contiguous()
    out = torch.empty(expected.shape, device="cuda", dtype=torch.bfloat16)
    sizes = torch.full((experts,), rows_per_expert, dtype=torch.int64)
    batches = x.view(experts, rows_per_expert, hidden)
    batched_out = out.view(experts, rows_per_expert, intermediate)
    transposed = nk.transpose(1, 2)
    methods = {
        "mcoplib_nk": lambda: gmm(x, nk, out, sizes, False, True),
        "mcoplib_kn": lambda: gmm(x, kn, out, sizes, False, False),
        # Same NK storage and activation rows as mcoplib_nk; no copies at dispatch.
        "balanced_bmm_nk": lambda: torch.bmm(batches, transposed, out=batched_out),
    }
    shape = dict(experts=experts, rows_per_expert=rows_per_expert, K=hidden, N=intermediate,
                 flops=2 * experts * rows_per_expert * hidden * intermediate)
    return methods, expected, out, shape


def device_trace(method, path):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(4):
            method()
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as temp:
        trace = Path(temp) / "trace.json"
        prof.export_chrome_trace(str(trace))
        events = json.loads(trace.read_text())["traceEvents"]
    # Retain the original device timing/launch metadata, omitting process and host identifiers.
    keys = ("name", "cat", "ph", "ts", "dur", "args")
    write(path, [{key: event[key] for key in keys if key in event}
                 for event in events if event.get("cat") in {"kernel", "gpu_memcpy", "gpu_memset"}])


def run(args):
    import mcoplib
    import mcoplib.op
    import mcoplib.sgl_grouped_gemm_cuda

    torch.manual_seed(20261128)
    torch.set_num_threads(2)
    device = torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count() == 1 and "C500" in device.name
    if args.op == "rms":
        methods, expected, out, shape = rms_case(args.rows, args.tilelang)
    else:
        methods, expected, out, shape = gmm_case(args.rows)
    if args.method:
        methods = {args.method: methods[args.method]}
    args.output.mkdir(parents=True, exist_ok=True)
    packages = ["torch", "mcoplib", "tilelang", "vllm-metax"]
    report = dict(operator=args.op, shape=shape, dtype="bfloat16", seed=20261128,
                  device=device.name, aps=device.multi_processor_count,
                  visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                  packages={p: metadata.version(p) for p in packages},
                  oneflow_available=importlib.util.find_spec("oneflow") is not None,
                  binaries={Path(m.__file__).name: hashlib.file_digest(open(m.__file__, "rb"), "sha256").hexdigest()
                            for m in (mcoplib.op, mcoplib.sgl_grouped_gemm_cuda)},
                  inner=args.inner, warmup=10, rounds=args.rounds,
                  rtol=0.012, atol=0.008, results={})
    for name, method in methods.items():
        out.fill_(float("nan"))
        method()
        actual = out.cpu().float()
        diff = (actual - expected).abs()
        torch.testing.assert_close(actual, expected, rtol=report["rtol"], atol=report["atol"])
        report["results"][name] = dict(max_abs_diff=diff.max().item(), mean_abs_diff=diff.mean().item(),
                                       samples_us=[])
        for _ in range(report["warmup"]):
            method()
    torch.cuda.synchronize()
    if args.counters:
        rt = ctypes.CDLL("libmcruntime.so")
        if rt.mcProfilerStart() != 0:
            raise RuntimeError("mcProfilerStart failed")
        for method in methods.values():
            method()
        torch.cuda.synchronize()
        if rt.mcProfilerStop() != 0:
            raise RuntimeError("mcProfilerStop failed")
    order = list(methods)
    rng = random.Random(20261128)
    for _ in range(args.rounds):
        rng.shuffle(order)
        for name in order:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(args.inner):
                methods[name]()
            end.record()
            end.synchronize()
            report["results"][name]["samples_us"].append(start.elapsed_time(end) * 1000 / args.inner)
    for name, result in report["results"].items():
        result["median_us"] = statistics.median(result["samples_us"])
        if "minimum_bytes" in shape:
            result["effective_GB_s"] = shape["minimum_bytes"] / result["median_us"] / 1000
        if "flops" in shape:
            result["useful_TFLOP_s"] = shape["flops"] / result["median_us"] / 1e6
        if args.trace:
            device_trace(methods[name], args.output / f"{name}.trace.json")
    write(args.output / "measurement.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("op", choices=("rms", "gmm"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--rows", type=int, required=True, help="Total rows for RMSNorm, per expert for GEMM.")
    parser.add_argument("--tilelang", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--counters", action="store_true")
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--inner", type=int, default=20)
    parser.add_argument("--method", help="Limit a hardware counter capture to one implementation.")
    with torch.inference_mode():
        run(parser.parse_args())
