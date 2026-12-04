"""Extend the accepted stage1 window source only to three observed mixed batches."""
import argparse
import json
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prepare import ANCHOR, MODULE, sha
from window_prepare import BRANCH as WINDOW_BRANCH, SITE, SITE_SHA, VARIANTS

CONTROL = "window_stage1_q2048"
CONTROL_SHA = "26efa2bd6370bf968b51d69b90a5353b4fedd4df426a2b1bcb75308a5221275d"
CANDIDATE = "mixed_window_stage1_q2048"
CANDIDATE_SHA = "809573cd4e2ecc059505f892609ea8fd886029513bc5f140705ba3426b4927af"
BRANCH = WINDOW_BRANCH.replace(
    "one full text window-prefill chunk", "one near-full window prefill plus one-token queries"
).replace(
    "head_size == 256 and max_seqlen_q == 2048 and num_seqs == 1 and not use_3d",
    "head_size == 256 and 2 <= num_seqs <= 4 and max_seqlen_q == 2049 - num_seqs and not use_3d",
).replace("launch_num_warps = 8", "launch_num_stages = 1")


def proposal(control):
    if sha(control) != CONTROL_SHA or control.count(ANCHOR.encode()) != 1:
        raise ValueError("Expected the exact accepted window-stage1 source and one launch anchor")
    return control.replace(ANCHOR.encode(), (BRANCH + ANCHOR).encode())


def verify(directory):
    data = json.loads((directory / "manifest.json").read_bytes())
    expected = {"baseline": CONTROL_SHA, CANDIDATE: CANDIDATE_SHA}
    control = (directory / "baseline" / MODULE).read_bytes()
    candidate = (directory / CANDIDATE / MODULE).read_bytes()
    if (data["baseline_variant"] != CONTROL or data["candidate"] != CANDIDATE
            or data["modules"] != expected or sha(control) != CONTROL_SHA
            or sha(candidate) != CANDIDATE_SHA or proposal(control) != candidate):
        raise ValueError("Mixed-window source or manifest mismatch")
    if data["sitecustomize"] != SITE_SHA or any(
        sha((directory / arm / "sitecustomize.py").read_bytes()) != SITE_SHA for arm in expected
    ):
        raise ValueError("Startup hook changed")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--control", type=Path, help="Existing hash-verified window_stage1_q2048 module")
    args = parser.parse_args()
    if VARIANTS[CONTROL].sha256 != CONTROL_SHA:
        raise ValueError("Historical accepted source identity changed")
    if args.control:
        original = args.control.read_bytes()
    else:
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "accepted"
            subprocess.run([sys.executable, "-P", str(HERE / "window_prepare.py"),
                            "--candidate", CONTROL, "--output", str(directory)], check=True)
            from window_prepare import verify as verify_window
            verify_window(directory, CONTROL)
            original = (directory / CONTROL / MODULE).read_bytes()
    candidate = proposal(original)
    if sha(candidate) != CANDIDATE_SHA:
        raise ValueError("Generated mixed-window source differs from its frozen SHA")
    args.output.mkdir(parents=True, exist_ok=False)
    for arm, source in (("baseline", original), (CANDIDATE, candidate)):
        target = args.output / arm
        compile(source, str(target / MODULE), "exec")
        target.mkdir()
        (target / MODULE).write_bytes(source)
        copyfile(SITE, target / "sitecustomize.py")
    manifest = {"baseline_variant": CONTROL, "candidate": CANDIDATE,
                "modules": {"baseline": CONTROL_SHA, CANDIDATE: CANDIDATE_SHA},
                "sitecustomize": SITE_SHA,
                "variable": "H256 SW1024 total-Q2048, 2..4 sequences, max-Q=2049-sequences: stage3 to stage1; all arithmetic unchanged"}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(verify(args.output)))


if __name__ == "__main__":
    main()
