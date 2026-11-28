"""Compare two CPU FP32 references using the BF16 inputs from benchmark.py."""

import argparse
import json
from pathlib import Path

import numpy as np


def export(case, folder):
    import torch

    from benchmark import data

    torch.manual_seed(20261128)
    torch.set_num_threads(2)
    rows, hidden, n, experts = 8192, 2816, 704, 8
    if case == "rms":
        x, w = data(rows, hidden).float(), data(hidden).float()
        ref = x * (x.square().mean(1, keepdim=True) + 1e-6).rsqrt() * w
    else:
        m = int(case.removeprefix("gmm"))
        x = data(experts * m, hidden).float()
        w = (data(experts, n, hidden).float() / hidden**0.5).to(torch.bfloat16).float()
        ref = torch.cat([a @ b.T for a, b in zip(x.split(m), w)])
    folder.mkdir(parents=True, exist_ok=True)
    for name, tensor in [("input", x), ("weight", w), ("expected", ref)]:
        np.save(folder / f"{name}.npy", tensor.numpy())


def check(case, folder, output):
    import oneflow as flow

    x, w = [flow.tensor(np.load(folder / f"{key}.npy"), device="cpu") for key in ("input", "weight")]
    ref = np.load(folder / "expected.npy")
    if case == "rms":
        actual = (x * flow.rsqrt(flow.mean(x * x, dim=1, keepdim=True) + 1e-6) * w).numpy()
    else:
        rows = int(case.removeprefix("gmm"))
        actual = flow.cat([flow.matmul(x[e * rows:(e + 1) * rows], w[e].transpose(0, 1))
                           for e in range(w.shape[0])], dim=0).numpy()
    np.testing.assert_allclose(actual, ref, rtol=1e-4, atol=3e-5)
    output.write_text(json.dumps(dict(case=case, version=flow.__version__, device="cpu",
                                      input=list(x.shape), weight=list(w.shape), shape=list(actual.shape),
                                      rtol=1e-4, atol=3e-5, max_abs_diff=float(np.abs(actual - ref).max())),
                                 indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["export", "check"])
    parser.add_argument("case", choices=["rms", "gmm128", "gmm1024"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "export":
        export(args.case, args.folder)
    elif args.output:
        check(args.case, args.folder, args.output)
    else:
        parser.error("check requires --output")
