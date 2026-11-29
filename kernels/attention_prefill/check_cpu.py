"""Check the candidate selector, CPU reference and trace correlation without a GPU."""
import argparse
import ast
import gzip
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures import reference
from prepare import CANDIDATES, MODULE, verify_modules
from profile_report import analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modules", type=Path, required=True)
    parser.add_argument("--candidate", choices=CANDIDATES, default="tile32")
    args = parser.parse_args()
    verify_modules(args.modules, args.candidate)
    if args.candidate == "warps8_q2048":
        from check_warps import audit
        audit(args.modules)
    if args.candidate == "pvacc_q2048":
        audit = Path(__file__).resolve().parents[2] / "results/raw/attention-prefill/pv-acc-analysis/check_proposal.py"
        subprocess.run([sys.executable, "-P", str(audit), str(args.modules / "baseline" / MODULE),
                        str(args.modules / args.candidate / MODULE)], check=True)
        from pv_cancellation import cancellation_input
        torch.set_num_threads(1)
        pages = torch.arange(63, -1, -1)
        cache = torch.zeros((64, 32, 1, 1024), dtype=torch.bfloat16)
        k, v = cache.split(512, dim=-1)
        q = torch.zeros((2048, 8, 512), dtype=torch.bfloat16)
        gold = cancellation_input({"q": q, "k": k, "v": v, "block_table": pages[None, :]})
        keys = k[pages, :, 0].reshape(2048, 512).double()
        vals = v[pages, :, 0].reshape(2048, 512).double()
        for row in (0, 15, 16, 31, 32, 1023, 1024, 1039, 2047):
            weights = (keys[:row + 1] @ q[row, 0].double()).softmax(dim=0)
            direct = weights @ vals[:row + 1]
            torch.testing.assert_close(gold[row, 0].double(), direct, rtol=1e-5, atol=1e-6)
        print("9 directed Q2048 boundaries matched explicit FP64 softmax")
    tree = ast.parse((args.modules / args.candidate / MODULE).read_bytes())
    branch = next(n for n in ast.walk(tree) if isinstance(n, ast.If) and
                  any(isinstance(s, ast.Assign) and ast.unparse(s.targets[0]) == "long_global" for s in n.body))
    select = compile(ast.Module(body=[branch], type_ignores=[]), "<actual candidate selector>", "exec")
    bf = torch.empty(1, dtype=torch.bfloat16)
    base = dict(q=bf, k=bf, v=bf, out=bf, head_size=512, tile_size=32, launch_num_stages=None,
                BLOCK_M=16, window_size=(-1, -1),
                num_query_heads=8, num_kv_heads=1, max_seqlen_q=2048, KVQuantMode=SimpleNamespace(NONE=0),
                kv_quant_mode=0, block_size=32, use_td=False, output_scale=None, softmax_scale=1.0,
                use_causal=True, use_per_seq_causal=False, sliding_window_val=0, use_mm_prefix=False,
                use_rswa=False, chunk_lookback=-1, use_alibi_slopes=False, use_qq_bias=False, sinks=None, softcap=0.0)
    toggles = [{}, {"max_seqlen_q": 1}, {"block_size": 16}, {"num_kv_heads": 4}, {"num_query_heads": 4},
               {"kv_quant_mode": 1}, {"kv_quant_mode": 3}, {"use_td": True}, {"use_causal": False},
               {"use_per_seq_causal": True}, {"sliding_window_val": 1024}, {"use_mm_prefix": True},
               {"use_rswa": True}, {"chunk_lookback": 3}, {"use_alibi_slopes": True}, {"use_qq_bias": True},
               {"sinks": bf}, {"softcap": 30.0}, {"output_scale": bf}, {"softmax_scale": 0.125},
               {"out": bf.float()}, {"k": bf.float()}, {"v": bf.float()}, {"q": bf.half()}, {"head_size": 256}]
    if args.candidate in ("blockm32_q2048", "pvacc_q2048", "warps8_q2048"):
        toggles.extend({"max_seqlen_q": n} for n in (17, 33, 2047, 2049))
    for change in toggles:
        state = dict(base, **change)
        if "sliding_window_val" in change:
            state["window_size"] = (change["sliding_window_val"] - 1, 0)
        exec(select, {"torch": torch}, state)
        targeted = change == {}
        if args.candidate == "tile32":
            wide = targeted or change.get("head_size") == 256
            assert state["tile_size"] == (32 if wide else 16), change
            assert state["launch_num_stages"] == (None if change.get("head_size") == 256 else 1), change
        else:
            assert state["BLOCK_M"] == (32 if targeted else 16), change
            assert state["tile_size"] == 32 and state["launch_num_stages"] is None, change
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(1751)
    for kv, length, qn, window in [(1, 19, 7, 0), (4, 19, 19, 5), (1, 31, 1, 0)]:
        q, k, v = [torch.randn(s, generator=g).bfloat16() for s in
                   [(qn, 8, 16), (length, kv, 16), (length, kv, 16)]]
        expected = torch.empty_like(q, dtype=torch.float32)
        for t, h in product(range(qn), range(8)):
            end = length - qn + t + 1
            start = max(0, end - window) if window else 0
            j = h // (8 // kv)
            p = (k[start:end, j].float() @ q[t, h].float()).softmax(0)
            expected[t, h] = p @ v[start:end, j].float()
        torch.testing.assert_close(reference(q, k, v, window, chunk=3), expected, atol=2e-5, rtol=2e-5)
    tag = "inferlab_attn/r0/n1/h512/q7/k19"
    calls = {tag: {"rank": 0, "layer": "synthetic", "args": {"max_seqlen_q": 7, "max_seqlen_k": 19},
                   "views": {"q": {"shape": [7, 8, 512]}, "k": {"shape": [5, 32, 1, 512]}}}}
    def event(name, cat, ts, dur, corr):
        return dict(name=name, ph="X", cat=cat, ts=ts, dur=dur, pid=0, tid=1, args={"correlation": corr})
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "example.json.gz"
        with gzip.open(trace, "wt") as stream:
            json.dump({"traceEvents": [event(tag, "user_annotation", 1, 99, 0),
                     event("mcLaunchKernel", "cuda_driver", 4, 2, 7),
                     event("kernel_unified_attention", "kernel", 112, 3, 7),
                     event("unrelated", "kernel", 120, 5, 8)]}, stream)
        summary = analyze(trace, calls)
        assert summary["all_kernel_active_union_us"] == 8 and list(summary["group_device_union_us"].values()) == [3]
    print(f"{len(toggles)} selector cases, 3 CPU reference fixtures and 1 trace correlation passed")


if __name__ == "__main__":
    main()
