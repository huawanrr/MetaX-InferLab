"""Pair the first measured burst's streamed token arrivals by identical prompt."""

import argparse
import json
from itertools import accumulate
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def read_run(directory):
    rows = json.loads((directory / "round-1.json").read_bytes())["records"]
    scheduler = [json.loads(line) for line in (directory / "scheduler.jsonl").read_bytes().splitlines()]
    prompts = json.loads((directory / "prompts.json").read_bytes())
    records = {}
    for row in rows:
        index = row["index"]
        matches = [record for record in scheduler if record["id"].startswith(row["response_id"])]
        if index in records or len(matches) != 1:
            raise ValueError(f"Ambiguous request {row['response_id']}")
        records[index] = (row, matches[0])
    return prompts, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prompts, pressure = read_run(args.raw / "pressure")
    controls, control = read_run(args.raw / "control")
    if prompts != controls or set(pressure) != set(control) or len(pressure) != 4:
        raise ValueError("Four matching prompts are required")

    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(11, 6.7))
    fig.subplots_adjust(left=.08, right=.97, top=.78, bottom=.12, hspace=.44, wspace=.18)
    fig.text(.08, .94, "When the KV cache fills", fontsize=21, weight="bold", color="#243842")
    fig.text(.08, .885, "Gemma 4 26B-A4B  /  BF16 cache  /  TP2  /  first four-request burst",
             fontsize=11, color="#52636c")
    colors = {"control": "#16766f", "pressure": "#a04460"}
    handles = [Line2D([], [], color=colors[key], lw=2.1, label=label)
               for key, label in (("control", "256 MiB budget per GPU"), ("pressure", "64 MiB budget per GPU"))]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.072, .84), ncol=2, frameon=False)

    last_seconds = max(row["arrivals_ms_and_count"][-1][0] for arm in (pressure, control)
                       for row, _ in arm.values()) / 1000
    for axis, index in zip(axes.flat, sorted(pressure), strict=True):
        prompt = prompts[index]
        for arm, (row, audit) in (("control", control[index]), ("pressure", pressure[index])):
            arrivals = row["arrivals_ms_and_count"]
            seconds = [0] + [t / 1000 for t, _ in arrivals]
            tokens = [0] + list(accumulate(n for _, n in arrivals))
            if tokens[-1] != row["usage"]["completion_tokens"] or tokens[-1] != audit["generated"]:
                raise ValueError(f"Client and scheduler disagree for {row['response_id']}")
            axis.step(seconds, tokens, where="post", color=colors[arm], lw=1.65)
        job = pressure[index][1]
        axis.set_title(f"Prompt {index + 1}   /   expected answer {prompt['expected']}",
                       loc="left", fontsize=11, weight="bold")
        eviction = "eviction" if job["preemptions"] == 1 else "evictions"
        axis.text(.035, .96, f"64 MiB   /   {job['preemptions']} {eviction}, {job['repeated']} replayed positions",
                  transform=axis.transAxes, va="top", fontsize=9, color="#594753",
                  bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85, "pad": 1.5})
        axis.set_ylim(0, 114)
        axis.set_xlim(0, last_seconds * 1.035)
        axis.set_yticks([0, 24, 48, 72, 96])
        axis.grid(axis="y", linestyle=":", alpha=.35)
        axis.spines[["top", "right"]].set_visible(False)
    for axis in axes[1]:
        axis.set_xlabel("Seconds since this request was sent")
    for axis in axes[:, 0]:
        axis.set_ylabel("Output tokens received")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
