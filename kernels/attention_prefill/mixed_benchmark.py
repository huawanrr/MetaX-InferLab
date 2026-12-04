"""Single-C500 mixed-batch gate against the accepted complete window-stage1 source."""
import argparse
import hashlib
from importlib import import_module, util
from importlib.metadata import version
import inspect
import json
import os
from pathlib import Path
import sys
import traceback

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from benchmark import inspect_launch, profile_once
from fixtures import make_inputs
from mixed_prepare import CANDIDATE, MODULE, verify
from window_benchmark import cache_artifacts, compare_outputs, time_cases

ARMS = ("baseline", CANDIDATE)
SERVING_MIXED_HASH = "4b50cb704850aa8ceac69d16cdfdf5ad222187bca32d73250436da781141c52b"


def cases():
    # Every possible prefill lane among two, three, or four valid sequences.
    # Each row has one near-full prefill and n-1 one-token queries, total Q=2048.
    targets = [
        ([2047, 1023], [2047, 1]),
        ([8193, 2047], [1, 2047]),
        ([6142, 1024, 1025], [2046, 1, 1]),
        ([8193, 4094, 8195], [1, 2046, 1]),
        ([8193, 8194, 2046], [1, 1, 2046]),
        ([2045, 1023, 1024, 1025], [2045, 1, 1, 1]),
        ([8193, 4093, 8195, 8196], [1, 2045, 1, 1]),
        ([8193, 8194, 8189, 8196], [1, 1, 2045, 1]),
        ([32769, 32770, 32771, 32765], [1, 1, 1, 2045]),
    ]
    for lengths, queries in targets:
        name = f"mixed-n{len(queries)}-prefill{queries.index(max(queries))}"
        yield name, lengths, queries, 256, 4, 1024, 16, False, True
    for name, lengths, queries, dim, heads, window, page, segmented in [
        ("accepted-c1-stage1", [8192], [2048], 256, 4, 1024, 16, False),
        ("c1-q2047-fallback", [4095], [2047], 256, 4, 1024, 16, False),
        ("q2049-fallback", [4096, 1025], [2048, 1], 256, 4, 1024, 16, False),
        ("two-prefill-fallback", [4096, 8192], [1024, 1024], 256, 4, 1024, 16, False),
        ("c5-fallback", [4092, 1023, 1024, 1025, 8193], [2044, 1, 1, 1, 1], 256, 4, 1024, 16, False),
        ("decode-c4-3d-fallback", [1023, 1024, 1025, 8193], [1, 1, 1, 1], 256, 4, 1024, 16, True),
        ("global-h512-mixed-fallback", [8193, 2047], [1, 2047], 512, 1, 0, 32, False),
        ("accepted-global-h512-w8", [4096], [2048], 512, 1, 0, 32, False),
        ("observed-tail-q2043", [8193, 8194, 8192], [1, 4, 2043], 256, 4, 1024, 16, False),
        ("observed-tail-q2035", [8193, 8194, 8195, 8192], [1, 1, 11, 2035], 256, 4, 1024, 16, False),
        ("observed-tail-total25", [8193, 8194, 8195, 8192], [1, 1, 1, 22], 256, 4, 1024, 16, False),
    ]:
        yield name, lengths, queries, dim, heads, window, page, segmented, False


CASES = list(cases())


def load_modules(directory):
    manifest = verify(directory)
    modules = {}
    for arm in ARMS:
        spec = util.spec_from_file_location("inferlab_mixed_" + arm, directory / arm / MODULE)
        module = util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        modules[arm] = module
    return manifest, modules


def make_case(case, backend):
    _, lengths, queries, dim, heads, window, page, segmented, _ = case
    common, expected = make_inputs(lengths, queries, dim, heads, window, page, backend, segmented)
    # The service passes integer zero. Triton specializes 0 and 0.0 differently.
    common.update(softcap=0, mm_prefix_clamp_sliding_window=True)
    if not segmented:
        common.update(seq_threshold_3D=32, num_par_softmax_segments=16)
    if dim == 256:
        actual = common["block_table"]
        table = actual.new_zeros((len(queries), 2080))
        if actual.size(1) > table.size(1):
            raise ValueError("Fixture exceeds the observed table stride")
        table[:, :actual.size(1)].copy_(actual)
        common["block_table"] = table
    stride = (32768, 2048, 512, 1) if dim == 256 else (32768, 1024, 1024, 1)
    if (any(common[key].stride() != stride for key in ("k", "v"))
            or common["v"].storage_offset() - common["k"].storage_offset() != dim):
        raise ValueError("KV view differs from the real interleaved backend")
    calls = {arm: dict(common, out=torch.full_like(common["q"], float("nan"))) for arm in ARMS}
    return calls, expected


def compare_launches(variants, target, queries):
    left, right = (variants[arm]["launches"] for arm in ARMS)
    if not left or len(left) != len(right) or target and len(left) != 1:
        raise ValueError("Wrong terminal launch count")
    for old, new in zip(left, right, strict=True):
        expected = dict(old["full_launch"])
        expected_compiler = {key: old["compiler"][key] for key in ("num_warps", "num_stages", "num_ctas")}
        if target:
            keys = ("HEAD_SIZE", "SLIDING_WINDOW", "BLOCK_M", "BLOCK_Q", "TILE_SIZE", "BLOCK_SIZE", "IS_3D", "num_seqs")
            if (old["kernel"] != "kernel_unified_attention"
                    or tuple(expected[key] for key in keys) != (256, 1024, 16, 8, 32, 16, False, len(queries))
                    or "num_stages" in expected or "num_warps" in expected
                    or old["grid"] != [256 + len(queries), 4]
                    or expected_compiler != {"num_warps": 4, "num_stages": 3, "num_ctas": 1}
                    or old["compiled_hash"] != SERVING_MIXED_HASH):
                raise ValueError("Target control differs from the real observed mixed launch")
            expected["num_stages"] = 1
            expected_compiler["num_stages"] = 1
        if (new["kernel"] != old["kernel"] or new["grid"] != old["grid"]
                or new["full_launch"] != expected
                or any(new["compiler"][key] != value for key, value in expected_compiler.items())
                or any(not isinstance(x["compiled_hash"], str) or len(x["compiled_hash"]) != 64 for x in (old, new))
                or (old["compiled_hash"] != new["compiled_hash"]) != target
                or not target and old["compiler"] != new["compiler"]):
            raise ValueError("Terminal parameters or executable differ beyond the selected stage")


def check_trace(events, launches):
    if len(events) != len(launches):
        raise ValueError("Unexpected number of separately profiled device kernels")
    for event, launch in zip(events, launches, strict=True):
        grid = launch["grid"]
        if (launch["kernel"] not in event["name"] or event["block"] != [64 * launch["compiler"]["num_warps"], 1, 1]
                or event["grid"][:len(grid)] != grid or any(value != 1 for value in event["grid"][len(grid):])
                or event["shared_memory"] != launch["compiler"]["shared"]):
            raise ValueError("Separate device trace differs from inspected executable")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modules", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--calls", type=int, default=3)
    parser.add_argument("--cpu-threads", type=int, default=8)
    args = parser.parse_args()
    if min(args.warmup, args.calls, args.cpu_threads) < 1 or torch.cuda.device_count() != 1:
        parser.error("Use positive counts and exactly one visible device")
    manifest, modules = load_modules(args.modules)
    backend = import_module("vllm_metax.v1.attention.backends.triton_attn").MacaTritonAttentionBackend
    torch.set_num_threads(args.cpu_threads)
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "measurements.json"
    report = {"status": "running", "source": manifest, "device": torch.cuda.get_device_properties(0).name,
              "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "observed_mixed_control_hash": SERVING_MIXED_HASH,
              "backend_sha256": hashlib.sha256(Path(inspect.getsourcefile(backend)).read_bytes()).hexdigest(),
              "versions": {name: version(name) for name in ("torch", "triton", "vllm", "vllm-metax")},
              "rounds": 3, "calls_per_leg": args.calls, "warmup_calls_per_arm": args.warmup,
              "cpu_threads": args.cpu_threads, "seed": 481, "atol": 0.025, "rtol": 0.03,
              "max_relative_l2": 0.02, "bf16_mismatches_allowed": 0,
              "timing_scope": "Three balanced ABBA/BAAB rounds. Event per-call time includes launch gaps; host includes synchronization. Separate profiler calls never enter timing medians.",
              "fixture_scope": "Synthetic Q/K/V and shuffled virtual pages, actual native KV strides. CPU FP32 suffix-causal sliding-window oracle. Control is the complete accepted c1 stage1 source.",
              "cases": []}

    def save():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(path)

    save()
    for index, case in enumerate(CASES):
        name, lengths, queries, dim, heads, window, page, segmented, target = case
        row = {"name": name, "lengths": lengths, "queries": queries, "head_dim": dim, "kv_heads": heads,
               "window": window, "page": page, "segmented": segmented, "target": target,
               "stage": "inputs", "variants": {}}
        report["cases"].append(row)
        save()
        try:
            calls, expected = make_case(case, backend)
            row["views"] = {key: {"shape": list(calls["baseline"][key].shape), "stride": list(calls["baseline"][key].stride()),
                                  "offset": calls["baseline"][key].storage_offset(), "dtype": str(calls["baseline"][key].dtype)}
                            for key in ("q", "k", "v", "out", "cu_seqlens_q", "seqused_k", "block_table")}
            for arm, module in modules.items():
                row["stage"] = "inspect_" + arm
                data = row["variants"][arm] = {"launches": []}
                inspect_launch(module, calls[arm], data["launches"], compare_all=True)
                data["cache_artifacts"] = [cache_artifacts(launch, args.output) for launch in data["launches"]]
            row["stage"] = "launch_validation"
            compare_launches(row["variants"], target, queries)
            row["stage"] = "numerical_validation"
            compare_outputs(calls, expected, row, CANDIDATE)
            row["stage"] = "interleaved_timing"
            time_cases(modules, calls, row, args, index, CANDIDATE)
            row["stage"] = "separate_device_trace"
            for arm, module in modules.items():
                dest = args.output / "traces" / name / (arm + ".json.gz")
                data = row["variants"][arm]
                data["device_events"] = profile_once(module, calls[arm], dest)
                data["trace"] = dest.relative_to(args.output).as_posix()
                check_trace(data["device_events"], data["launches"])
            row.update(status="passed", stage="complete")
            del calls, expected
        except Exception as exc:
            row.update(status="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
            report.update(status="failed", failed_cases=[name])
            raise
        finally:
            save()
        print(name, row["status"], row["control_over_candidate"], flush=True)
    report["status"] = "passed"
    save()


if __name__ == "__main__":
    main()
