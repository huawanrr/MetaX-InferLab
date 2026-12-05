import argparse
import hashlib
from pathlib import Path
from shutil import copyfile


MODULE = "triton_unified_attention.py"
CONTROL_SHA = "940912ee3e65cdd6efd72b327e8be7ffc397eb6bf0db3e8bb78d82d8703d0fb6"
CANDIDATE_SHA = "feb840dade3e0a8085246f1d1896028a716c95e9a83443156523e7e813ab716f"
SITE_SHA = "199917f7a68ffc56c217de54efda877ef42329951766d64704d4f41eac8546d9"
ANCHOR = b"    launch_kwargs: dict[str, int] = {}\n"
BRANCH = b"""    if (
        head_size == 256 and not use_3d and num_seqs == 1
        and num_query_heads == 16 and num_kv_heads == 8 and block_size == 16
        and max_seqlen_q == q.shape[0] == 2048 and max_seqlen_k in (2048, 4096, 6144, 8192)
        and q.stride() == out.stride() == (4096, 256, 1)
        and k.stride() == v.stride() == (65536, 512, 8192, 1)
        and v.storage_offset() - k.storage_offset() == 256
        and block_table.stride() == (2080, 1)
        and q.dtype == k.dtype == v.dtype == out.dtype == torch.bfloat16
        and kv_quant_mode == KVQuantMode.NONE and window_size == (1023, 0)
        and use_causal and not use_per_seq_causal and softmax_scale == 1.0 and softcap == 0
        and not (use_mm_prefix or use_rswa or use_td or use_alibi_slopes or use_qq_bias)
        and output_scale is None and sinks is None and chunk_lookback < 0
        and BLOCK_M == 16 and BLOCK_Q == 8 and tile_size == 32
        and launch_num_warps is None and launch_num_stages is None
    ):
        launch_num_stages = 1
"""


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def proposal(source):
    if sha(source) != CONTROL_SHA or source.count(ANCHOR) != 1:
        raise ValueError("Expected the previously used eager C500 compatibility module")
    return source.replace(ANCHOR, BRANCH + ANCHOR)


def prepare(control, destination):
    site = control / "sitecustomize.py"
    if sha(site.read_bytes()) != SITE_SHA:
        raise ValueError("Unexpected isolated attention import hook")
    candidate = proposal((control / MODULE).read_bytes())
    if sha(candidate) != CANDIDATE_SHA:
        raise ValueError("The generated TP2 producer source has changed")
    compile(candidate, str(destination / MODULE), "exec")
    destination.mkdir()
    (destination / MODULE).write_bytes(candidate)
    copyfile(site, destination / site.name)
    return CANDIDATE_SHA


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare a private TP2 C500 Prefill launch override")
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(prepare(args.baseline, args.output))
