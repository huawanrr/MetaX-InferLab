"""Plot a same-card empirical GEMM roofline and the recorded launch resources."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    return json.loads(path.read_text())


def roofline(raw, output):
    rates = read(raw / "roofline/calibration.json")
    peak = rates["dense_reference_TFLOP_s"]
    bandwidth = rates["copy_reference_GB_s"] / 1000
    x = np.geomspace(10, 1200)
    fig, ax = plt.subplots(figsize=(7.8, 4.8), layout="constrained")
    ax.loglog(x, np.minimum(x * bandwidth, peak), color="#707d84", lw=2)
    ax.text(180, peak * 1.10, f"BF16 GEMM reference   {peak:.1f} TFLOP/s", fontsize=9)
    ax.text(12, 31, f"Copy reference\n{bandwidth:.2f} TB/s", color="#52606c", fontsize=9)
    for run, marker in [("gmm128_batched", "o"), ("gmm1024", "s")]:
        measurement = read(raw / run / "measurement.json")
        s = measurement["shape"]
        e, m, k, n = (s[key] for key in ("experts", "rows_per_expert", "K", "N"))
        byte_count = 2 * e * (m * k + k * n + m * n)
        ai = s["flops"] / byte_count
        for method, label, color in [("mcoplib_nk", "Grouped", "#88415a"),
                                      ("balanced_bmm_nk", "Batched", "#17635d")]:
            rate = measurement["results"][method]["useful_TFLOP_s"]
            ax.scatter(ai, rate, color=color, marker=marker, s=70, zorder=3)
            ax.annotate(f"{label} · {m} rows", (ai, rate), xytext=(7, -12),
                        textcoords="offset points", fontsize=9, color=color)
    ax.set(title="C500  |  Eight equal-sized expert GEMMs", xlabel="Useful arithmetic intensity (FLOP / minimum byte)",
           ylabel="Useful throughput (TFLOP/s)", xlim=(10, 1200), ylim=(5, 400))
    ax.grid(True, which="major", linestyle=":", alpha=0.5)
    fig.savefig(output / "kernel_roofline.png", dpi=160)
    plt.close(fig)


def resources(raw, output):
    metrics = [("registers per thread", "Registers / thread"),
               ("shared memory", "Shared memory (KiB)"),
               ("est. achieved occupancy %", "Profiler occupancy estimate (%)")]
    cases = [("rms8192", "mcoplib", "RMSNorm · stock"),
             ("rms8192", "tilelang_128", "RMSNorm · 128 threads"),
             ("rms8192", "tilelang_256", "RMSNorm · 256 threads"),
             ("gmm128_batched", "mcoplib_nk", "Grouped GEMM · NK"),
             ("gmm128_batched", "balanced_bmm_nk", "Batched GEMM · NK")]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True, layout="constrained")
    y = np.arange(len(cases))
    for ax, (key, label) in zip(axs, metrics):
        vals = [read(raw / folder / f"{method}.trace.json")[0]["args"][key] for folder, method, _ in cases]
        if key == "shared memory":
            vals = [v / 1024 for v in vals]
        ax.barh(y, vals, height=.5, color=["#677988", "#17635d", "#4f867f", "#88415a", "#934f5a"])
        for i, val in enumerate(vals):
            ax.text(val + max(vals) * .015, i, f"{val:.2g}" if val < 1 else f"{val:g}", va="center", fontsize=9)
        ax.set(xlabel=label, xlim=(0, max(vals) * 1.28))
        if key.endswith("%"):
            ax.set_xticks([0, 25, 50, 75, 100])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", linestyle=":", alpha=.4)
    axs[0].set_yticks(y, [label for _, _, label in cases])
    axs[0].invert_yaxis()
    fig.suptitle("C500  |  Resources recorded for each kernel launch", x=.03, ha="left")
    fig.savefig(output / "kernel_launch_resources.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    roofline(args.raw, args.output)
    resources(args.raw, args.output)
