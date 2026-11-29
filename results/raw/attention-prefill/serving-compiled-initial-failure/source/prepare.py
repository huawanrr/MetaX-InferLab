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
CANDIDATES = ("tile32", "blockm32", "blockm32_q2048")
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
    raise ValueError(f"Unknown candidate: {name}")


def sha(data):
    return hashlib.sha256(data).hexdigest()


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
    outputs = {"baseline": baseline.encode(), args.candidate: candidate_source(baseline, args.candidate).encode()}
    if sha(outputs["baseline"]) != COMPAT_SHA:
        raise ValueError("Reconstructed baseline differs from the deployed C500 override")
    site = Path(__file__).resolve().parents[2] / "scripts/c500_triton_attention/sitecustomize.py"
    manifest = {"stock": STOCK_SHA, "candidate": args.candidate,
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
