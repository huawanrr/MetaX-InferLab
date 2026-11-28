"""Plot every measured TTFT in the paired prefix-cache experiment."""

from pathlib import Path
import argparse
import json
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record_directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fig, ax = plt.subplots(figsize=(8.3, 3.35), layout="constrained")
    colors = {"baseline": "#176567", "no_prefix": "#9E433B"}
    modes = (("baseline", "cache on"), ("no_prefix", "cache off"))
    shapes = (("repeated_prefix", "Repeated prompt"), ("unique_prefix", "Unique prompt"))
    labels = []
    for index, (case, subtitle) in enumerate(shapes):
        for mode_index, (mode, title) in enumerate(modes):
            records = [json.loads(line) for line in
                       (args.record_directory / mode / "workload/requests.jsonl").read_text().splitlines()]
            samples = [r["ttft_ms"] for r in records if r["case"] == case and r["ok"]]
            if len(samples) != 3:
                raise ValueError(f"expected three successful samples for {mode}/{case}")
            y = 3 - (2 * index + mode_index)
            center = median(samples)
            ax.hlines(y, 0, center, color=colors[mode], alpha=.22, lw=2)
            ax.scatter(samples, [y + offset for offset in (-.085, 0, .085)],
                       facecolor="white", edgecolor=colors[mode], s=30, linewidth=1.7, zorder=3)
            ax.text(max(samples) + 11, y, f"{center:.0f} ms", va="center", fontsize=10, color=colors[mode])
            labels.append(f"{subtitle}  /  {title}")
    ax.set_yticks([3, 2, 1, 0], labels)
    ax.set_ylim(-.48, 3.5)
    ax.set_xlim(left=0, right=ax.get_xlim()[1] * 1.12)
    ax.set_xlabel("Client time to first token (ms)")
    ax.set_title("Gemma 4 26B-A4B  ·  TP2 on C500", loc="left", weight="bold", pad=12)
    ax.grid(axis="x", color="#D9DDDA", linewidth=.7)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
