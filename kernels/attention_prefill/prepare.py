"""Freeze the stock C500 kernel and create two isolated import directories."""
import argparse
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
from shutil import copyfile


STOCK_SHA = "992a2bc892e2e2b43fbd3c8163816ccf7e97ced56cb542bd827adb0ddb2df9fa"
COMPAT_SHA = "940912ee3e65cdd6efd72b327e8be7ffc397eb6bf0db3e8bb78d82d8703d0fb6"
MODULE = "triton_unified_attention.py"
CANDIDATES = ("tile32", "blockm32", "blockm32_q2048", "pvacc_q2048", "warps8_q2048")
HASHES = {"compat_tile16": COMPAT_SHA,
          "tile32": "adba04553c166f57b2750574070fdd4c1f47ce3e0a3a2ddc1499e3fd11890b01",
          "blockm32": "d3a617a9e8f695bf4c8f8722748088788929ada4548e8c67a7a3f939791b53bd",
          "blockm32_q2048": "5890064c5a1c425598c9ff813cb18cc5a5d17579bb27e87076cc5c4fcc6070cf",
          "pvacc_q2048": "591e23ce7516a3f4a64bd1520d41f894256eeed359f418e57008aa0745274189",
          "warps8_q2048": "d3e60b5b8fdf9002e5ed6f9cdf08950b5253c5a0ae5083f7174af5a8a2e2063b"}
ANCHOR = "    launch_kwargs: dict[str, int] = {}\n"
COMPAT = """    # C500: keep the 512-wide BF16 attention tiles within 64 KiB.
    if head_size == 512 and q.element_size() == 2:
        tile_size = min(tile_size, 16)
        launch_num_stages = 1
"""
LONG_GLOBAL = """        long_global = (
            q.dtype == torch.bfloat16 and k.dtype == torch.bfloat16 and v.dtype == torch.bfloat16
            and num_query_heads == 8 and num_kv_heads == 1 and max_seqlen_q > 1
            and kv_quant_mode == KVQuantMode.NONE and block_size == 32 and not use_td
            and output_scale is None and out.dtype == torch.bfloat16 and softmax_scale == 1.0
            and use_causal and not use_per_seq_causal and sliding_window_val == 0
            and not use_mm_prefix and not use_rswa and chunk_lookback < 0
            and not use_alibi_slopes and not use_qq_bias and sinks is None and softcap == 0
        )
"""
CANDIDATE = COMPAT.replace("        tile_size = min(tile_size, 16)",
                           LONG_GLOBAL + "        tile_size = min(tile_size, 32 if long_global else 16)")
BLOCK_Q_LINE = "    BLOCK_Q = BLOCK_M // num_queries_per_kv\n"
BLOCKM = ("    if head_size == 512 and q.element_size() == 2:\n"
          + LONG_GLOBAL.replace("sliding_window_val == 0", "window_size[0] < 0")
          + "        if long_global:\n"
            "            BLOCK_M = 32\n")


def candidate_source(baseline, name):
    if name == "tile32":
        if baseline.count(COMPAT) != 1:
            raise ValueError("Ambiguous frozen compatibility branch")
        return baseline.replace(COMPAT, CANDIDATE)
    if name in ("blockm32", "blockm32_q2048"):
        # Match the leading newline and indentation to exclude the nested H256 path.
        anchor = "\n" + BLOCK_Q_LINE
        if baseline.count(anchor) != 1:
            raise ValueError("Ambiguous first BLOCK_Q assignment")
        branch = BLOCKM
        if name == "blockm32_q2048":
            branch = branch.replace("max_seqlen_q > 1", "max_seqlen_q == 2048")
        return baseline.replace(anchor, "\n" + branch + BLOCK_Q_LINE)
    if name == "warps8_q2048":
        if sha(baseline.encode()) != HASHES["blockm32_q2048"]:
            raise ValueError("Eight warps require the exact Q2048 BLOCK_M32 control")
        if baseline.count(COMPAT) != 1:
            raise ValueError("Ambiguous compatibility launch configuration")
        return baseline.replace(COMPAT, COMPAT + "        if long_global:\n            launch_num_warps = 8\n")
    if name == "pvacc_q2048":
        if sha(baseline.encode()) != HASHES["blockm32_q2048"]:
            raise ValueError("PV accumulation requires the exact Q2048 BLOCK_M32 control")
        edits = [
            ("    MM_PREFIX_CLAMP_SW: tl.constexpr = False,\n):\n    # Per-(token, head) scale caches",
             "    MM_PREFIX_CLAMP_SW: tl.constexpr = False,\n    PV_ACCUMULATE: tl.constexpr = False,\n):\n    # Per-(token, head) scale caches"),
            ("        else:\n            acc += tl.dot(P.to(V.dtype), V)\n",
             "        elif PV_ACCUMULATE:\n            acc = tl.dot(P.to(V.dtype), V, acc=acc)\n"
             "        else:\n            acc += tl.dot(P.to(V.dtype), V)\n"),
            ("    if head_size == 512 and q.element_size() == 2:\n        long_global = (",
             "    long_global = False\n    if head_size == 512 and q.element_size() == 2:\n        long_global = ("),
            ("        USE_TD_QO=use_td_qo,\n", "        USE_TD_QO=use_td_qo,\n        PV_ACCUMULATE=long_global,\n"),
        ]
        for old, new in edits:
            if baseline.count(old) != 1:
                raise ValueError(f"Ambiguous PV source anchor: {old}")
            baseline = baseline.replace(old, new)
        return baseline
    raise ValueError(f"Unknown candidate: {name}")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def baseline_variant(candidate):
    return "blockm32_q2048" if candidate in ("pvacc_q2048", "warps8_q2048") else "compat_tile16"


def verify_modules(directory, candidate):
    manifest = json.loads((directory / "manifest.json").read_text())
    control = baseline_variant(candidate)
    recorded_control = manifest.get("baseline_variant", "compat_tile16")
    expected_hashes = {"baseline": HASHES[control], candidate: HASHES[candidate]}
    if (manifest["stock"] != STOCK_SHA or manifest.get("candidate", "tile32") != candidate
            or recorded_control != control or manifest["modules"] != expected_hashes):
        raise ValueError("Manifest disagrees with the frozen source or requested comparison")
    previous = (directory / "baseline" / MODULE).read_bytes()
    proposed = (directory / candidate / MODULE).read_bytes()
    if sha(previous) != HASHES[control] or sha(proposed) != HASHES[candidate]:
        raise ValueError("Prepared module differs from the expected source hash")
    if candidate_source(previous.decode(), candidate).encode() != proposed:
        raise ValueError("The proposed module cannot be derived from the exact control")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock", type=Path, help="frozen source, defaults to the installed vLLM module")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate", choices=CANDIDATES, default="tile32")
    args = parser.parse_args()
    stock = args.stock
    if stock is None:
        stock = Path(next(iter(find_spec("vllm").submodule_search_locations))) / "v1/attention/ops" / MODULE
    original = stock.read_bytes()
    if sha(original) != STOCK_SHA:
        raise ValueError("Installed kernel differs from the frozen 31B baseline")
    source = original.decode()
    if source.count(ANCHOR) != 1:
        raise ValueError("Ambiguous launch site")
    baseline = source.replace(ANCHOR, COMPAT + ANCHOR)
    if sha(baseline.encode()) != COMPAT_SHA:
        raise ValueError("Reconstructed baseline differs from the deployed C500 override")
    control = baseline_variant(args.candidate)
    if control != "compat_tile16":
        baseline = candidate_source(baseline, control)
    outputs = {"baseline": baseline.encode(), args.candidate: candidate_source(baseline, args.candidate).encode()}
    if sha(outputs["baseline"]) != HASHES[control] or sha(outputs[args.candidate]) != HASHES[args.candidate]:
        raise ValueError("The generated control or candidate does not match its frozen hash")
    site = Path(__file__).resolve().parents[2] / "scripts/c500_triton_attention/sitecustomize.py"
    manifest = {"stock": STOCK_SHA, "candidate": args.candidate, "baseline_variant": control,
                "modules": {name: sha(data) for name, data in outputs.items()},
                "sitecustomize": sha(site.read_bytes())}
    args.output.mkdir(parents=True, exist_ok=False)
    for name, data in outputs.items():
        folder = args.output / name
        compile(data, str(folder / MODULE), "exec")
        folder.mkdir()
        (folder / MODULE).write_bytes(data)
        copyfile(site, folder / "sitecustomize.py")
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
