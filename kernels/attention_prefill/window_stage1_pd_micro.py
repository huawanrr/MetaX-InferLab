import argparse
from importlib import import_module, util
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

import torch

from benchmark import inspect_launch
from fixtures import make_inputs
from window_benchmark import cache_artifacts, compare_outputs, time_cases


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "distributed" / "pd"))
from window_stage1_prepare import MODULE, prepare


CONTROL_HASH = "a0d9eb66fad643bd48c11a79f901d99f55d9a3a116d42fc241ad8c07838dc870"
GLOBAL_HASH = "629a7d390427359d10ecb5cb6b5007439dd0931a771857f9fed9d73cdc707f66"
HISTORIES = (2048, 4096, 6144, 8192)
CASES = [(f"window-q2048-k{k}", 256, 8, 2048, k, True) for k in HISTORIES] + [
    ("window-q2047-tail", 256, 8, 2047, 8192, False),
    ("window-unobserved-history", 256, 8, 2048, 8191, False),
    ("global-h512", 512, 2, 2048, 2048, False),
]


def load_module(name, directory):
    spec = util.spec_from_file_location(f"inferlab_pd_{name}", directory / MODULE)
    module = util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def construct_case(backend, dim, heads, queries, history):
    window, page = (1024, 16) if dim == 256 else (0, 32)
    common, expected = make_inputs([history], [queries], dim, heads, window, page, backend, query_heads=16)
    common.update(softcap=0, mm_prefix_clamp_sliding_window=bool(window),
                  seq_threshold_3D=16, num_par_softmax_segments=16)
    for key in ("k_descale", "v_descale"):
        common[key] = torch.ones((), dtype=torch.float32, device="cuda").expand(1, heads)
    original = common["block_table"]
    common["block_table"] = original.new_zeros((1, 33280 // page))
    common["block_table"][:, :original.shape[1]] = original
    k, v = common["k"], common["v"]
    expected_stride = (65536, 512, 8192, 1) if window else (65536, 1024, 32768, 1)
    if (k.stride() != expected_stride or v.stride() != expected_stride
            or v.storage_offset() - k.storage_offset() != dim
            or common["q"].stride() != (16 * dim, dim, 1)):
        raise ValueError("Synthetic Q/K/V differs from the producer's HND layout")
    calls = {name: dict(common, out=torch.full_like(common["q"], float("nan"))) for name in ("baseline", "stage1")}
    return calls, expected


def check_compilation(old, new, dim, target):
    before = old["compiler"]
    after = new["compiler"]
    expected_args = dict(old["full_launch"])
    if target:
        expected_args["num_stages"] = 1
        constants = ("HEAD_SIZE", "SLIDING_WINDOW", "BLOCK_M", "BLOCK_Q", "TILE_SIZE", "BLOCK_SIZE")
        if (old["compiled_hash"] != CONTROL_HASH or old["grid"] != [257, 8]
                or before != {"num_stages": 3, "num_warps": 4, "num_ctas": 1, "shared": 58368}
                or tuple(expected_args[k] for k in constants) != (256, 1024, 16, 8, 32, 16)
                or "num_stages" in old["full_launch"] or "num_warps" in old["full_launch"]
                or after["num_stages"] != 1 or after["num_warps"] != 4 or after["num_ctas"] != 1
                or not 0 < after["shared"] < before["shared"]):
            raise ValueError("The target micro-case does not match the observed producer specialization")
    elif before != after or (dim == 512 and old["compiled_hash"] != GLOBAL_HASH):
        raise ValueError("A fallback compiler configuration changed or missed the observed global key")
    if (old["kernel"] != new["kernel"] or old["kernel"] != "kernel_unified_attention"
            or old["grid"] != new["grid"] or expected_args != new["full_launch"]
            or (old["compiled_hash"] != new["compiled_hash"]) != target):
        raise ValueError("The candidate varied something other than num_stages on the target kernel")


def describe_layout(kwargs):
    return {key: {"shape": list(kwargs[key].shape), "stride": list(kwargs[key].stride()),
                  "storage_offset": kwargs[key].storage_offset(), "dtype": str(kwargs[key].dtype)}
            for key in ("q", "k", "v", "out", "block_table")}


def main():
    parser = argparse.ArgumentParser(description="Time the observed TP2 Mooncake Prefill specialization on one C500")
    parser.add_argument("--control", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--calls", type=int, default=3)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or min(args.calls, args.warmup) < 1 or os.environ.get("VLLM_KV_CACHE_LAYOUT") != "HND":
        parser.error("Use exactly one C500 and VLLM_KV_CACHE_LAYOUT=HND")
    torch.set_num_threads(8)
    args.output.mkdir()
    candidate = args.output / "stage1"
    candidate_sha = prepare(args.control, candidate)
    modules = {"baseline": load_module("baseline", args.control), "stage1": load_module("stage1", candidate)}
    backend = import_module("vllm_metax.v1.attention.backends.triton_attn").MacaTritonAttentionBackend
    report = {"candidate_source_sha256": candidate_sha, "torch": str(torch.__version__), "triton": version("triton"),
              "gpu": torch.cuda.get_device_properties(0).name, "visible_device": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "kv_layout": "HND", "status": "running", "cases": [], "warmup_calls_per_arm": args.warmup,
              "calls_per_leg": args.calls, "rounds": 3, "atol": 0.025, "rtol": 0.03, "max_relative_l2": 0.02}
    path = args.output / "measurements.json"
    for index, (name, dim, heads, queries, history, target) in enumerate(CASES):
        row = {"name": name, "head_dim": dim, "q_heads": 16, "kv_heads": heads, "query_tokens": queries,
               "key_tokens": history, "target": target, "variants": {}}
        report["cases"].append(row)
        try:
            calls, expected = construct_case(backend, dim, heads, queries, history)
            row["views"] = describe_layout(calls["baseline"])
            for arm, module in modules.items():
                variants = row["variants"][arm] = {"launches": []}
                inspect_launch(module, calls[arm], variants["launches"], compare_all=True)
            old, = row["variants"]["baseline"]["launches"]
            new, = row["variants"]["stage1"]["launches"]
            check_compilation(old, new, dim, target)
            compare_outputs(calls, expected, row, "stage1")
            time_cases(modules, calls, row, args, index, "stage1")
            if index == 0:
                row["compiler_cache"] = {arm: cache_artifacts(launch, args.output)
                                         for arm, launch in (("baseline", old), ("stage1", new))}
                if not all(value["files"] for value in row["compiler_cache"].values()):
                    raise ValueError("Missing local compiler artifacts for the timed target")
            row["status"] = "passed"
            print(name, row["median_us"], flush=True)
        except Exception as error:
            row["status"] = report["status"] = "failed"
            row["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    report["status"] = "passed"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
