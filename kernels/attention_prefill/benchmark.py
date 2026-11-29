"""Compare 31B TP4-shaped Prefill on one C500. Requires a new output directory."""
import argparse
import gzip
import hashlib
from importlib import import_module, util
from importlib.metadata import version
import inspect
import json
import math
from pathlib import Path
import random
import shutil
from statistics import median
import sys
import tempfile
import traceback

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures import make_inputs
from prepare import CANDIDATES, MODULE, verify_modules


def load_variants(directory, candidate):
    manifest = verify_modules(directory, candidate)
    modules = {}
    for name in ("baseline", candidate):
        path = directory / name / MODULE
        spec = util.spec_from_file_location(f"inferlab_{name}_unified_attention", path)
        obj = util.module_from_spec(spec)
        sys.modules[spec.name] = obj
        spec.loader.exec_module(obj)
        modules[name] = obj
    return manifest, modules


class LaunchObserver:
    """Observe only the separate inspection call. Timed calls use the real JITFunction."""
    def __init__(self, original, name, records, tensor_roles=None):
        self.original = original
        self.name = name
        self.records = records
        self.tensor_roles = tensor_roles

    def __getitem__(self, grid):
        launch = self.original[grid]
        def capture(*args, **kwargs):
            keys = ("TILE_SIZE", "BLOCK_M", "BLOCK_Q", "BLOCK_SIZE", "IS_3D", "USE_TD",
                    "HEAD_SIZE", "SLIDING_WINDOW", "num_stages", "num_warps", "PV_ACCUMULATE")
            event = {"kernel": self.name, "grid": list(grid),
                     "arguments": {k: kwargs[k] for k in keys if k in kwargs}}
            if self.tensor_roles is not None:
                if args:
                    raise ValueError("Unexpected positional argument in frozen PV launch")
                def describe(value):
                    if torch.is_tensor(value):
                        return {"tensor_roles": self.tensor_roles[id(value)], "shape": list(value.shape),
                                "stride": list(value.stride()), "offset": value.storage_offset(),
                                "dtype": str(value.dtype)}
                    return value if value is None or isinstance(value, (bool, int, float, str)) else str(value)
                event["full_launch"] = {k: describe(v) for k, v in kwargs.items()}
            self.records.append(event)
            compiled = launch(*args, **kwargs)
            meta = getattr(compiled, "metadata", None)
            event["compiler"] = {key: getattr(meta, key, None) for key in
                                 ("shared", "num_stages", "num_warps", "num_ctas")}
            event["compiled_hash"] = getattr(compiled, "hash", None)
            event["registers"] = getattr(compiled, "n_regs", None)
            event["spills"] = getattr(compiled, "n_spills", None)
            return compiled
        return capture


def inspect_launch(module, kwargs, records, compare_all=False):
    saved = {k: getattr(module, k) for k in ("kernel_unified_attention", "reduce_segments")}
    try:
        roles = None
        if compare_all:
            roles = {}
            for key, value in kwargs.items():
                if torch.is_tensor(value):
                    roles.setdefault(id(value), []).append(key)
        for name, obj in saved.items():
            setattr(module, name, LaunchObserver(obj, name, records, roles))
        module.unified_attention(**kwargs)
        torch.cuda.synchronize()
    finally:
        for name, obj in saved.items():
            setattr(module, name, obj)


def profile_once(module, kwargs, destination):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as trace:
        module.unified_attention(**kwargs)
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "trace.json"
        trace.export_chrome_trace(str(path))
        destination.parent.mkdir(parents=True, exist_ok=True)
        with path.open("rb") as raw, gzip.open(destination, "wb") as compressed:
            shutil.copyfileobj(raw, compressed)
        events = json.loads(path.read_bytes())["traceEvents"]
    selected = []
    for event in events:
        if event.get("cat") == "kernel" and event.get("ph") == "X":
            args = event.get("args", {})
            selected.append({"name": event["name"], "start_us": event["ts"], "duration_us": event["dur"],
                             "stream": args.get("stream"),
                             "grid": args.get("grid"), "block": args.get("block"),
                             "registers_per_thread": args.get("registers per thread"),
                             "shared_memory": args.get("shared memory")})
    if not selected or not all(e["duration_us"] > 0 for e in selected):
        raise RuntimeError("The separate device profile contains no timed kernels")
    return sorted(selected, key=lambda e: e["start_us"])


def run_case(case, modules, backend, args, row):
    name, lengths, queries, dim, heads, window, page, segmented = case
    row.update(name=name, lengths=lengths, queries=queries, head_dim=dim, query_heads=8,
               kv_heads=heads, sliding_window=window, page=page, segmented=segmented)
    common, expected = make_inputs(lengths, queries, dim, heads, window, page, backend, segmented)
    if name == "pv-cancellation-q2048":
        from pv_cancellation import cancellation_input
        expected = cancellation_input(common)
    row["kv_view"] = {key: {"shape": list(common[key].shape), "stride": list(common[key].stride()),
                            "storage_offset": common[key].storage_offset()} for key in ("k", "v")}
    # The four-KV-head window layers distinguish NHD from HND unambiguously.
    # Both tuples came from the same real TP4 request as the global H512 view.
    profiled_strides = {(512, 1, 32): (32768, 1024, 1024, 1),
                        (256, 4, 16): (32768, 2048, 512, 1)}
    expected_stride = profiled_strides.get((dim, heads, page))
    if expected_stride is not None:
        for key in ("k", "v"):
            if common[key].stride() != expected_stride:
                raise ValueError(f"TP4 {key} stride {common[key].stride()} differs from {expected_stride}")
        if common["v"].storage_offset() - common["k"].storage_offset() != dim:
            raise ValueError("K/V offset differs from the profiled interleaved cache")
    calls = {v: dict(common, out=torch.empty_like(common["q"])) for v in modules}
    row["variants"] = {}
    for variant, module in modules.items():
        data = row["variants"][variant] = {"inspection_launches": [], "event_us_per_call": []}
        calls[variant]["out"].fill_(float("nan"))
        inspect_launch(module, calls[variant], data["inspection_launches"], args.candidate in ("pvacc_q2048", "warps8_q2048"))
        actual = calls[variant]["out"].cpu().float()
        data["nonfinite_elements"] = int((~actual.isfinite()).sum())
        if data["nonfinite_elements"]:
            raise ValueError(f"{variant} produced {data['nonfinite_elements']} non-finite elements")
        difference = actual - expected
        data["max_absolute_error_vs_cpu"] = difference.abs().max().item()
        data["relative_l2_error_vs_cpu"] = (difference.norm() / expected.norm().clamp_min(1e-30)).item()
        if args.candidate == "pvacc_q2048":
            quantiles = torch.quantile(difference.abs().flatten(), torch.tensor([0.5, 0.95, 0.99, 0.999]))
            data["absolute_error_quantiles_vs_cpu"] = dict(zip(("p50", "p95", "p99", "p99.9"), quantiles.tolist()))
        torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.025)
        if data["relative_l2_error_vs_cpu"] > 0.02:
            raise ValueError(f"{variant} relative L2 error {data['relative_l2_error_vs_cpu']:.6g} exceeds 0.02")
    first, second = (row["variants"][v]["inspection_launches"] for v in modules)
    if not first or not second or first[0]["kernel"] != "kernel_unified_attention":
        raise ValueError("Missing launch metadata")
    active = dim == 512 and heads == 1 and max(queries) > 1 and window == 0 and page == 32
    if args.candidate in ("blockm32_q2048", "pvacc_q2048", "warps8_q2048"):
        active = active and max(queries) == 2048
    for i, (a, b) in enumerate(zip(first, second, strict=True)):
        expected_args = dict(a["arguments"])
        expected_grid = a["grid"]
        if args.candidate == "warps8_q2048":
            old = a["full_launch"]
            expected_launch = dict(old)
            if active and i == 0:
                assert a["compiler"]["num_warps"] == 4
                assert (old["BLOCK_M"], old["BLOCK_Q"], old["TILE_SIZE"], old["num_stages"]) == (32, 4, 16, 1)
                expected_args["num_warps"] = 8
                expected_launch["num_warps"] = 8
            assert b["full_launch"] == expected_launch
            assert b["compiler"]["num_warps"] == (8 if active and i == 0 else a["compiler"]["num_warps"])
            for key in ("num_stages", "num_ctas"):
                assert a["compiler"][key] == b["compiler"][key]
        elif args.candidate == "pvacc_q2048":
            old = a["full_launch"]
            new = dict(b["full_launch"])
            if i == 0:
                assert new.pop("PV_ACCUMULATE") is active and "PV_ACCUMULATE" not in old
                expected_args["PV_ACCUMULATE"] = active
                if active:
                    assert (old["BLOCK_M"], old["BLOCK_Q"], old["TILE_SIZE"], old["num_stages"]) == (32, 4, 16, 1)
            assert old == new
            for key in ("num_warps", "num_stages", "num_ctas"):
                assert a["compiler"][key] == b["compiler"][key]
        elif active and i == 0:
            assert expected_args["TILE_SIZE"] == 16 and expected_args["num_stages"] == 1
            if args.candidate == "tile32":
                expected_args["TILE_SIZE"] = 32
            else:
                assert (expected_args["BLOCK_M"], expected_args["BLOCK_Q"]) == (16, 2)
                assert expected_grid == [sum(queries) // 2 + len(queries), heads]
                expected_args.update(BLOCK_M=32, BLOCK_Q=4)
                expected_grid = [sum(queries) // 4 + len(queries), heads]
        assert b["arguments"] == expected_args and b["grid"] == expected_grid and a["kernel"] == b["kernel"]
    if segmented and len(first) != 2:
        raise ValueError("The requested segmented decode was not observed")
    output_diff = calls["baseline"]["out"].float() - calls[args.candidate]["out"].float()
    row["max_absolute_difference_between_variants"] = output_diff.abs().max().item()
    row["different_output_elements_between_variants"] = output_diff.count_nonzero().item()
    if args.candidate == "warps8_q2048":
        # Numeric equality treats signed zeros as equal; this gate compares all BF16 bits.
        bits_differ = (calls["baseline"]["out"].contiguous().view(torch.int16) !=
                       calls[args.candidate]["out"].contiguous().view(torch.int16))
        row["different_output_bitpatterns_between_variants"] = bits_differ.count_nonzero().item()
        if row["different_output_bitpatterns_between_variants"]:
            row["first_different_bitpattern_index"] = bits_differ.nonzero()[0].tolist()
            raise ValueError(f"{args.candidate} failed the exact BF16 output gate: "
                             f"{row['different_output_bitpatterns_between_variants']} bit patterns differ")
        del bits_differ
    elif not active:
        assert torch.equal(calls["baseline"]["out"], calls[args.candidate]["out"])
    if args.candidate == "pvacc_q2048":
        row["pvacc_q2048_active"] = second[0]["arguments"]["PV_ACCUMULATE"]
    elif args.candidate == "warps8_q2048":
        row["warps8_q2048_active"] = second[0]["compiler"]["num_warps"] != first[0]["compiler"]["num_warps"]
    else:
        changed_arg = "TILE_SIZE" if args.candidate == "tile32" else "BLOCK_M"
        row[f"{args.candidate}_active"] = second[0]["arguments"][changed_arg] != first[0]["arguments"][changed_arg]
    del output_diff
    for variant, module in modules.items():
        for _ in range(args.warmup):
            module.unified_attention(**calls[variant])
    torch.cuda.synchronize()
    rng = random.Random(481)
    arm_names = list(modules)
    orders = [arm_names if i % 2 == 0 else arm_names[::-1] for i in range(args.rounds)]
    rng.shuffle(orders)
    row["round_order"] = orders
    # Instantiate both event handles before the first measured interval. Stream
    # elapsed time can still include host launch gaps; separate Kineto device
    # events provide the kernel-only timing for each variant.
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    end.record()
    end.synchronize()
    for order in orders:
        for variant in order:
            start.record()
            for _ in range(args.calls):
                modules[variant].unified_attention(**calls[variant])
            end.record()
            end.synchronize()
            data = row["variants"][variant]
            elapsed_us = start.elapsed_time(end) * 1000 / args.calls
            if not math.isfinite(elapsed_us) or elapsed_us <= 0:
                raise ValueError(f"Invalid GPU event time for {name}/{variant}: {elapsed_us} us")
            data["event_us_per_call"].append(elapsed_us)
            data["event_median_us"] = median(data["event_us_per_call"])
    for variant, module in modules.items():
        relative = Path("traces") / name / f"{variant}.json.gz"
        data = row["variants"][variant]
        data["trace"] = relative.as_posix()
        data["kineto_device_events"] = profile_once(module, calls[variant], args.output / relative)
        # Specialization can change the complete symbol. Match actual launched
        # kernel functions and expected multiplicities, keeping original names.
        names = [e["name"] for e in data["kineto_device_events"]]
        launches = [e["kernel"] for e in data["inspection_launches"]]
        if len(names) != len(launches) or any(kernel not in symbol for kernel, symbol in zip(launches, names)):
            raise ValueError(f"Device symbols do not match observed unified-attention launches: {names}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modules", type=Path, required=True)
    parser.add_argument("--candidate", choices=CANDIDATES, default="tile32")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--global-kernel-block", type=int, choices=(16, 32), required=True,
                        help="31B global manager page is 32; confirm the backend kernel view on the serving rank")
    parser.add_argument("--backend-class", default="vllm_metax.v1.attention.backends.triton_attn:MacaTritonAttentionBackend",
                        help="active backend module:class that allocates KV")
    parser.add_argument("--suite", choices=("smoke", "long", "all"), default="all")
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--calls", type=int, default=3)
    parser.add_argument("--cpu-threads", type=int, default=8)
    args = parser.parse_args()
    if min(args.rounds, args.calls, args.warmup, args.cpu_threads) < 1:
        parser.error("workload sizes must be positive")
    if torch.cuda.device_count() != 1:
        parser.error("select exactly one C500 through CUDA_VISIBLE_DEVICES")
    manifest, modules = load_variants(args.modules, args.candidate)
    torch.set_num_threads(args.cpu_threads)
    namespace, cls = args.backend_class.split(":")
    backend = getattr(import_module(namespace), cls)
    backend_sha = hashlib.sha256(Path(inspect.getsourcefile(backend)).read_bytes()).hexdigest()
    props = torch.cuda.get_device_properties(0)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"source": manifest, "torch": str(torch.__version__), "device": props.name,
              "triton": version("triton"), "vllm": version("vllm"), "vllm_metax": version("vllm-metax"),
              "kv_backend_sha256": backend_sha,
              "shared_memory_limit": getattr(props, "shared_memory_per_block", None),
              "backend": args.backend_class, "global_kernel_block": args.global_kernel_block,
              "rounds": args.rounds, "calls": args.calls, "warmup": args.warmup,
              "cpu_reference_threads": args.cpu_threads, "softmax_scale": 1.0, "seed": 481,
              "reference_checks": {"atol": 0.025, "rtol": 0.03, "max_relative_l2": 0.02},
              "event_scope": "elapsed stream time including launch gaps for repeated calls on the same KV",
              "status": "in_progress", "cases": []}
    path = args.output / "measurements.json"
    def save():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(path)
    page = args.global_kernel_block
    cases = []
    if args.suite in ("smoke", "all"):
        cases = [
            ("odd-tail", [257], [17], 512, 1, 0, page, False),
            ("ragged-prefill-decode", [257, 193, 68], [1, 33, 17], 512, 1, 0, page, False),
            ("smaller-kernel-page", [257], [17], 512, 1, 0, 16, False),
            ("global-decode-2d", [257], [1], 512, 1, 0, page, False),
            ("global-decode-segmented", [257], [1], 512, 1, 0, page, True),
            ("31b-windowed", [1041], [33], 256, 4, 1024, 16, False),
            ("windowed-512-fallback", [257], [17], 512, 1, 48, page, False),
        ]
        if args.candidate in ("blockm32_q2048", "pvacc_q2048", "warps8_q2048") and args.suite == "smoke":
            cases.append(("q2048-kv2048", [2048], [2048], 512, 1, 0, page, False))
        if args.candidate == "pvacc_q2048" and page == 32:
            cases.append(("pv-cancellation-q2048", [2048], [2048], 512, 1, 0, page, False))
    if args.suite in ("long", "all"):
        cases.extend((f"q2048-kv{n}", [n], [2048], 512, 1, 0, page, False)
                     for n in (2048, 8192, 32768))
    for case in cases:
        record = {"name": case[0]}
        report["cases"].append(record)
        try:
            run_case(case, modules, backend, args, record)
            record["status"] = "pass"
        except Exception as err:
            record.update(status="failed", error=f"{type(err).__name__}: {err}",
                          traceback=traceback.format_exc())
            report["status"] = "failed"
            raise
        finally:
            save()
        print(case[0], record["status"], flush=True)
    activated = [r["name"] for r in report["cases"] if r[f"{args.candidate}_active"]]
    report[f"{args.candidate}_activated_cases"] = activated
    report["status"] = "passed" if activated else "not_applicable"
    if not activated:
        report["reason"] = "All collected launches retained the compatibility parameters"
    save()
    return 0 if activated else 3


if __name__ == "__main__":
    sys.exit(main())
