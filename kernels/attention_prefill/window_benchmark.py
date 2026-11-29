"""One-device H256/SW1024 experiment against the accepted TP4 global-W8 source."""
import argparse
import base64
import hashlib
from importlib import import_module, util
from importlib.metadata import version
import inspect
import json
import os
from pathlib import Path
import shutil
from statistics import median
import sys
from time import perf_counter_ns
import traceback

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from benchmark import inspect_launch, profile_once
from fixtures import make_inputs
from window_prepare import CANDIDATE, MODULE, VARIANTS, verify

SERVING_WINDOW_HASH = "0f5c289a5bbc89c17231815cc51846f191d2c6201349da6536b189bd4629bca0"
CASES = [
    (f"window-q2048-k{k}", [k], [2048], 256, 4, 1024, 16, True)
    for k in (2048, 4096, 6144, 8192, 32768)
] + [
    ("short-window-edge", [1041], [33], 256, 4, 1024, 16, False),
    ("q2047-fallback", [4096], [2047], 256, 4, 1024, 16, False),
    ("ragged-fallback", [4096, 1025], [2048, 1], 256, 4, 1024, 16, False),
    ("global-h512-w8-fallback", [2048], [2048], 512, 1, 0, 32, False),
]


def load_modules(directory, candidate=CANDIDATE):
    manifest = verify(directory, candidate)
    modules = {}
    for arm in ("baseline", candidate):
        spec = util.spec_from_file_location("inferlab_window_" + arm, directory / arm / MODULE)
        module = util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        modules[arm] = module
    return manifest, modules


def make_case(case, backend, candidate=CANDIDATE):
    _, lengths, queries, dim, heads, window, page, _ = case
    common, expected = make_inputs(lengths, queries, dim, heads, window, page, backend)
    common.update(softcap=0, mm_prefix_clamp_sliding_window=True, seq_threshold_3D=32,
                  num_par_softmax_segments=16)
    if dim == 256:
        actual = common["block_table"]
        table = actual.new_zeros((len(queries), 2080))
        table[:, :actual.size(1)].copy_(actual)
        common["block_table"] = table
    stride = (32768, 2048, 512, 1) if dim == 256 else (32768, 1024, 1024, 1)
    if (any(common[k].stride() != stride for k in ("k", "v")) or
            common["v"].storage_offset() - common["k"].storage_offset() != dim):
        raise ValueError("KV cache differs from the profiled interleaved layout")
    calls = {arm: dict(common, out=torch.full_like(common["q"], float("nan"))) for arm in ("baseline", candidate)}
    return calls, expected


def compare_launches(variants, target, candidate=CANDIDATE):
    a, b = (variants[arm]["launches"] for arm in ("baseline", candidate))
    if len(a) != 1 or len(b) != 1:
        raise ValueError("Expected one unified prefill launch per arm")
    old, new = a[0], b[0]
    expected = dict(old["full_launch"])
    setting = VARIANTS[candidate]
    launch_keys = ("num_warps", "num_stages", "num_ctas")
    expected_compiler = {k: old["compiler"][k] for k in launch_keys}
    if target:
        keys = ("HEAD_SIZE", "SLIDING_WINDOW", "BLOCK_M", "BLOCK_Q", "TILE_SIZE", "BLOCK_SIZE")
        if (tuple(expected[k] for k in keys) != (256, 1024, 16, 8, 32, 16)
                or "num_warps" in expected or "num_stages" in expected or old["grid"] != [257, 4]
                or expected_compiler != {"num_warps": 4, "num_stages": 3, "num_ctas": 1}):
            raise ValueError("Target control launch differs from the measured H256 window baseline")
        expected[setting.parameter] = setting.value
        expected_compiler[setting.parameter] = setting.value
    if (new["kernel"] != old["kernel"] or old["kernel"] != "kernel_unified_attention"
            or new["grid"] != old["grid"] or expected != new["full_launch"]
            or any(new["compiler"][k] != expected_compiler[k] for k in launch_keys)
            or not all(isinstance(e["compiled_hash"], str) and len(e["compiled_hash"]) == 64 for e in (old, new))
            or (old["compiled_hash"] != new["compiled_hash"]) != target):
        raise ValueError("Observed launch or compilation differs from the single-variable design")


def compare_outputs(calls, expected, row, candidate=CANDIDATE):
    outputs = {arm: kw["out"].cpu().contiguous() for arm, kw in calls.items()}
    if any(t.dtype != torch.bfloat16 for t in outputs.values()):
        raise ValueError("Expected native BF16 results")
    first, second = (outputs[arm].view(torch.int16).flatten() for arm in ("baseline", candidate))
    mismatch = first != second
    count = int(mismatch.sum())
    row["bf16_bits"] = {"elements": first.numel(), "mismatches": count}
    if count:
        index = int(mismatch.byte().argmax())
        row["bf16_bits"].update(first_flat_index=index, control_word=int(first[index]) & 65535,
                                candidate_word=int(second[index]) & 65535)
    failures = []
    for arm, tensor in outputs.items():
        actual = tensor.float()
        counts = int((~actual.isfinite()).sum())
        result = row["variants"][arm]["fp32"] = {"nonfinite": counts}
        if counts:
            failures.append(arm + " produced nonfinite output")
            continue
        diff = actual - expected
        result["max_absolute"] = float(diff.abs().max())
        result["relative_l2"] = float(diff.norm() / expected.norm().clamp_min(1e-30))
        try:
            torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.025)
        except AssertionError as error:
            failures.append(arm + " failed CPU FP32 reference: " + str(error))
        if result["relative_l2"] > 0.02:
            failures.append(arm + " exceeded the relative L2 limit")
    if count:
        failures.append(f"{count} BF16 bit patterns differ")
    if failures:
        raise ValueError(". ".join(failures))


def timed(module, kwargs, calls, start, end):
    torch.cuda.synchronize()
    begin = perf_counter_ns()
    start.record()
    for _ in range(calls):
        module.unified_attention(**kwargs)
    end.record()
    end.synchronize()
    wall_us = (perf_counter_ns() - begin) / (1000 * calls)
    event_us = start.elapsed_time(end) * 1000 / calls
    if min(event_us, wall_us) <= 0:
        raise ValueError("Invalid elapsed time")
    return {"event_us": event_us, "host_us": wall_us}


def time_cases(modules, calls, row, args, index, candidate=CANDIDATE):
    arms = ("baseline", candidate)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    end.record()
    end.synchronize()
    for _ in range(args.warmup):
        for arm in arms:
            modules[arm].unified_attention(**calls[arm])
    torch.cuda.synchronize()
    row["timing"] = []
    for r in range(3):
        order = arms if (r + index) % 2 == 0 else arms[::-1]
        steps = []
        for arm in (*order, *reversed(order)):
            steps.append({"arm": arm, **timed(modules[arm], calls[arm], args.calls, start, end)})
        paired = {arm: {key: median(s[key] for s in steps if s["arm"] == arm)
                        for key in ("event_us", "host_us")} for arm in arms}
        row["timing"].append({"round": r + 1, "steps": steps, "per_arm": paired})
    medians = {arm: {key: median(r["per_arm"][arm][key] for r in row["timing"])
                     for key in ("event_us", "host_us")} for arm in arms}
    row["median_us"] = medians
    row["control_over_candidate"] = {key: medians["baseline"][key] / medians[candidate][key]
                                     for key in ("event_us", "host_us")}


def cache_artifacts(launch, output):
    """Save the local compiler artifact group when the runtime uses the standard Triton cache."""
    digest = launch["compiled_hash"]
    token = base64.b32encode(bytes.fromhex(digest)).decode("ascii").rstrip("=")
    root = Path(os.environ.get("TRITON_CACHE_DIR") or Path.home() / ".triton/cache")
    folder = root / token
    result = {"cache_key": token, "files": {}}
    for src in sorted(folder.glob("*")):
        if not src.is_file() or src.name.startswith("__grp__"):
            continue
        dest = output / "compiler-cache" / digest / src.name
        raw = src.read_bytes()
        if dest.exists():
            if raw != dest.read_bytes():
                raise ValueError(f"Compiler artifact changed within run: {src.name}")
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
        result["files"][src.name] = hashlib.sha256(raw).hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modules", type=Path, required=True)
    parser.add_argument("--candidate", choices=VARIANTS, default=CANDIDATE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--calls", type=int, default=3)
    parser.add_argument("--cpu-threads", type=int, default=8)
    args = parser.parse_args()
    if min(args.warmup, args.calls, args.cpu_threads) < 1 or torch.cuda.device_count() != 1:
        parser.error("Use positive counts and exactly one visible C500")
    manifest, modules = load_modules(args.modules, args.candidate)
    backend = import_module("vllm_metax.v1.attention.backends.triton_attn").MacaTritonAttentionBackend
    props = torch.cuda.get_device_properties(0)
    torch.set_num_threads(args.cpu_threads)
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "measurements.json"
    report = {"status": "running", "source": manifest, "device": props.name,
              "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "prior_serving_window_compiled_hash": SERVING_WINDOW_HASH,
              "shared_memory_limit": getattr(props, "shared_memory_per_block", None),
              "torch": str(torch.__version__), "triton": version("triton"), "vllm": version("vllm"),
              "vllm_metax": version("vllm-metax"),
              "backend_sha256": hashlib.sha256(Path(inspect.getsourcefile(backend)).read_bytes()).hexdigest(),
              "rounds": 3, "calls_per_leg": args.calls, "warmup_calls_per_arm": args.warmup,
              "cpu_threads": args.cpu_threads, "seed": 481, "atol": 0.025, "rtol": 0.03,
              "max_relative_l2": 0.02, "bf16_mismatches_allowed": 0,
              "timing_scope": "Each round times both AB and BA. Per-call event includes launch gaps. "
                              "Host includes event recording and synchronization. Each arm uses the same input tensors.",
              "fixture_scope": "CPU FP32 suffix-causal oracle. Random synthetic activations and shuffled virtual pages. "
                               "Page pool capacity and page IDs are synthetic. Ragged case is a guard check.",
              "cases": []}
    def save():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(path)

    save()
    failed = []
    for index, case in enumerate(CASES):
        name, lengths, queries, dim, heads, window, page, target = case
        row = {"name": name, "lengths": lengths, "queries": queries, "head_dim": dim, "kv_heads": heads,
               "window": window, "page": page, "target": target, "stage": "inputs", "variants": {}}
        report["cases"].append(row)
        save()
        try:
            calls, expected = make_case(case, backend, args.candidate)
            for arm, module in modules.items():
                row["stage"] = "inspect_" + arm
                data = row["variants"][arm] = {"launches": []}
                inspect_launch(module, calls[arm], data["launches"], compare_all=True)
                if target:
                    data["cache_artifacts"] = cache_artifacts(data["launches"][0], args.output)
                    if arm == "baseline":
                        row["control_matches_prior_serving_hash"] = data["launches"][0]["compiled_hash"] == SERVING_WINDOW_HASH
            row["stage"] = "launch_validation"
            compare_launches(row["variants"], target, args.candidate)
            row["stage"] = "numerical_validation"
            compare_outputs(calls, expected, row, args.candidate)
            row["stage"] = "interleaved_timing"
            time_cases(modules, calls, row, args, index, args.candidate)
            row["stage"] = "separate_device_trace"
            for arm, module in modules.items():
                dest = args.output / "traces" / name / (arm + ".json.gz")
                data = row["variants"][arm]
                data["device_events"] = profile_once(module, calls[arm], dest)
                event, = data["device_events"]
                launch, = data["launches"]
                data["trace"] = dest.relative_to(args.output).as_posix()
                if ("kernel_unified_attention" not in event["name"] or
                        event["block"][0] != 64 * launch["compiler"]["num_warps"]
                        or event["grid"][:2] != launch["grid"]
                        or event["shared_memory"] != launch["compiler"]["shared"]):
                    raise ValueError("Separate device trace differs from inspected executable")
            row.update(stage="complete", status="passed")
            del calls, expected
        except Exception as exc:
            row.update(status="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
            failed.append(name)
            report["failed_cases"] = failed
            # Retain independent fallback checks for the original W8 run. Each new
            # candidate is a separate run and stops at the first failed gate.
            if args.candidate != CANDIDATE or not isinstance(exc, (ValueError, AssertionError)):
                report["status"] = "failed"
                raise
        finally:
            save()
        print(name, row["status"], row.get("control_over_candidate", row.get("error")), flush=True)
    report["status"] = "failed" if failed else "passed"
    save()
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
