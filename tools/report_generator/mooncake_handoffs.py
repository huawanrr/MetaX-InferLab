import gzip
import json
from pathlib import Path
from statistics import median
import tarfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


RESULTS = Path(__file__).resolve().parents[2] / "results"
ARMS = ("baseline", "stage1")
INK, MUTED, GRID = "#1B3342", "#4B6170", "#D6E1E3"
BASE, STAGE = "#AC5230", "#006E68"


def canvas(height):
    fig, ax = plt.subplots(figsize=(9.4, height))
    fig.subplots_adjust(left=0.125, right=0.975, top=0.82, bottom=0.21)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=11, colors=MUTED, pad=6)
    ax.set_xlabel("Seconds from simultaneous release", color=MUTED, labelpad=6, fontsize=11)
    return fig, ax


def handoffs(summary):
    waves = [summary["waves"][f"measured-{index}"] for index in range(1, 4)]
    fig, ax = canvas(3.65)
    ax.set_xlim(0, 113)
    ax.set_xticks(range(0, 100, 20))
    ax.set_ylim(-0.55, 3.55)
    ax.set_yticks([3, 2, 1, 0], ["1st KV", "2nd KV", "3rd KV", "4th KV"])
    for order, y in enumerate([3, 2, 1, 0]):
        control, candidate = [
            median(w[arm]["handoff_order"][order]["after_wave_start_ms"] for w in waves) / 1000
            for arm in ARMS
        ]
        ax.plot([candidate, control], [y, y], color="#93AAAD", lw=2.4)
        ax.scatter(control, y, c=BASE, s=64, marker="o", zorder=3, label="3 stages" if order == 0 else None)
        ax.scatter(candidate, y, c=STAGE, s=70, marker="D", zorder=3, label="1 stage" if order == 0 else None)
        for x, dx, align, color in [(candidate, -9, "right", STAGE), (control, 9, "left", BASE)]:
            ax.annotate(f"{x:.2f}", (x, y), xytext=(dx, 0), textcoords="offset points",
                        ha=align, va="center", fontsize=11, color=color, weight="bold")
        ax.text(111, y, f"{control - candidate:.2f}", ha="right", va="center", color=INK, fontsize=12)
    ax.axvline(99, color=GRID, lw=1)
    ax.text(111, 3.97, "Earlier (s)", ha="right", va="center", fontsize=11, weight="bold", color=INK)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.03, 1.02), ncol=2, frameon=False,
              handletextpad=0.15, columnspacing=1.35, fontsize=11, labelcolor=INK)
    fig.savefig(RESULTS / "figures/mooncake-handoffs.png", dpi=210, facecolor="white")
    plt.close(fig)


def output_intervals():
    fig, ax = canvas(2.95)
    ax.set_xlim(0, 101)
    ax.set_xticks(range(0, 101, 20))
    ax.set_ylim(-0.52, 1.52)
    ax.set_yticks([1, 0], ["3 stages", "1 stage"])
    ax.set_title("First to last output token   /   Measured wave 1", loc="left",
                 fontsize=12, weight="bold", color=INK, pad=9)
    archive = RESULTS / "raw/pd/window-stage1-c4/evidence.tar.gz"
    with tarfile.open(archive) as bundle:
        for arm, y, color in zip(ARMS, [1, 0], [BASE, STAGE], strict=True):
            member = bundle.extractfile(f"{arm}/measured-1.json.gz")
            wave = json.loads(gzip.decompress(member.read()))
            start = wave["wave_start_ns"]
            for request in wave["requests"]:
                events = request["response"]["chunk_arrivals"]
                first = (events[0][0] - start) / 1e9
                last = (events[-1][0] - start) / 1e9
                ax.barh(y, last - first, height=0.58, left=first, color=color)
                ax.text((first + last) / 2, y, f"slot {request['slot']}", ha="center",
                        va="center", fontsize=10, color="white", weight="bold")
    fig.savefig(RESULTS / "figures/mooncake-output-intervals.png", dpi=210, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    path = RESULTS / "processed/pd-window-stage1-c4.json"
    handoffs(json.loads(path.read_bytes()))
    output_intervals()
