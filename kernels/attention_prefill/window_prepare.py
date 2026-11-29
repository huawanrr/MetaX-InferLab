"""Prepare the accepted global W8 control and a single window-kernel launch change."""
import argparse
import json
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
import tempfile
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prepare import ANCHOR, HASHES, MODULE, sha, verify_modules

CONTROL = "warps8_q2048"
CANDIDATE = "window_warps8_q2048"
CANDIDATE_SHA = "d99f54c4773531779752309e2b25f1b62e89916f1864ccd4a0e40297654d4260"


class Variant(NamedTuple):
    parameter: str
    value: int
    sha256: str


VARIANTS = {
    CANDIDATE: Variant("num_warps", 8, CANDIDATE_SHA),
    "window_warps2_q2048": Variant("num_warps", 2, "dd6f6a9fe3316ab5c6f9be0223a4da375043346b1753ca395921f13fa6dac5da"),
    "window_stage1_q2048": Variant("num_stages", 1, "26efa2bd6370bf968b51d69b90a5353b4fedd4df426a2b1bcb75308a5221275d"),
    "window_stage2_q2048": Variant("num_stages", 2, "69266b0ec3c8f2c3458b648aad954d346df1f2aa07c704e19c797b70d90a5628"),
}
SITE = HERE.parents[1] / "scripts/c500_triton_attention/sitecustomize.py"
SITE_SHA = "199917f7a68ffc56c217de54efda877ef42329951766d64704d4f41eac8546d9"
BRANCH = """    # C500 31B TP4: one full text window-prefill chunk in the native interleaved layout.
    if (
        head_size == 256 and max_seqlen_q == 2048 and num_seqs == 1 and not use_3d
        and num_query_heads == 8 and num_kv_heads == 4 and block_size == 16
        and q.dtype == torch.bfloat16 and k.dtype == torch.bfloat16 and v.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16 and kv_quant_mode == KVQuantMode.NONE
        and q.shape[0] == 2048 and q.stride() == out.stride() == (2048, 256, 1)
        and k.stride() == v.stride() == (32768, 2048, 512, 1)
        and use_causal and not use_per_seq_causal and window_size[0] == 1023 and window_size[1] == 0
        and not use_td and output_scale is None and softmax_scale == 1.0 and softcap == 0
        and not use_mm_prefix and not use_rswa and chunk_lookback < 0
        and not use_alibi_slopes and not use_qq_bias and sinks is None
        and BLOCK_M == 16 and BLOCK_Q == 8 and tile_size == 32
    ):
        launch_num_warps = 8
"""


def proposal(control, name=CANDIDATE):
    if sha(control) != HASHES[CONTROL] or control.count(ANCHOR.encode()) != 1:
        raise ValueError("Expected the exact global W8 control with one launch-kwargs anchor")
    variant = VARIANTS[name]
    branch = BRANCH.replace("launch_num_warps = 8", f"launch_{variant.parameter} = {variant.value}")
    return control.replace(ANCHOR.encode(), (branch + ANCHOR).encode())


def verify(directory, name=CANDIDATE):
    data = json.loads((directory / "manifest.json").read_bytes())
    expected = {"baseline": HASHES[CONTROL], name: VARIANTS[name].sha256}
    original = (directory / "baseline" / MODULE).read_bytes()
    candidate = (directory / name / MODULE).read_bytes()
    if (data["baseline_variant"] != CONTROL or data["candidate"] != name
            or data["modules"] != expected or sha(candidate) != expected[name] or proposal(original, name) != candidate):
        raise ValueError("Window comparison source or manifest mismatch")
    if data["sitecustomize"] != SITE_SHA or any(
        sha((directory / arm / "sitecustomize.py").read_bytes()) != SITE_SHA for arm in expected
    ):
        raise ValueError("The prepared startup hook differs from the accepted control")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate", choices=VARIANTS, default=CANDIDATE)
    parser.add_argument("--control", type=Path, help="Use an existing hash-verified global W8 module")
    args = parser.parse_args()
    if args.control:
        original = args.control.read_bytes()
    else:
        with tempfile.TemporaryDirectory() as temp:
            baseline_dir = Path(temp) / "global"
            subprocess.run([sys.executable,"-P",str(HERE/"prepare.py"),"--output",str(baseline_dir),
                            "--candidate",CONTROL], check=True)
            verify_modules(baseline_dir, CONTROL)
            original = (baseline_dir / CONTROL / MODULE).read_bytes()
    variant = VARIANTS[args.candidate]
    proposed = proposal(original, args.candidate)
    if sha(proposed) != variant.sha256:
        raise ValueError("Generated window candidate differs from its frozen SHA")
    args.output.mkdir(parents=True, exist_ok=False)
    for arm, source in (("baseline", original), (args.candidate, proposed)):
        path = args.output / arm
        compile(source, str(path/MODULE), "exec")
        path.mkdir()
        (path/MODULE).write_bytes(source)
        copyfile(SITE, path/"sitecustomize.py")
    manifest = {"baseline_variant": CONTROL, "candidate": args.candidate,
                "modules": {"baseline": sha(original), args.candidate: sha(proposed)},
                "sitecustomize": sha(SITE.read_bytes()),
                "variable": f"H256 SW1024 exact-Q2048 {variant.parameter}; all arithmetic unchanged"}
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(verify(args.output, args.candidate)))


if __name__ == "__main__":
    main()
