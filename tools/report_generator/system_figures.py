"""Draw the topology, model and transfer diagrams used by the experiment guide."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle


OUTPUT = Path(__file__).resolve().parents[2] / "results/figures"
INK = "#233842"
GREEN = "#246d68"
RED = "#94485f"
PALE = "#e3eeea"
ROSE = "#f3e5e7"
MUTED = "#51626a"


def panel(ax, title):
    ax.set(xlim=(0, 10), ylim=(0, 5), aspect="auto")
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=15, weight="bold", color=INK, pad=5)


def note(ax, x, y, value, **kwargs):
    ax.text(x, y, value, va="center", color=kwargs.pop("color", MUTED),
            fontsize=kwargs.pop("fontsize", 10), **kwargs)


def box(ax, x, y, w, h, label, accent=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.09",
                                facecolor=ROSE if accent else PALE, edgecolor="none"))
    note(ax, x + w / 2, y + h / 2, label, ha="center", fontsize=10,
         color=RED if accent else GREEN)


def arrow(ax, x1, y1, x2, y2, *, two_way=False):
    ax.annotate("", (x2, y2), (x1, y1),
                arrowprops={"arrowstyle": "<->" if two_way else "->", "lw": 1.25, "color": MUTED})


def topology(ax):
    panel(ax, "Physical locality")
    for x, group, cpu, cards in [(0, "NUMA 0", "0-31, 64-95", [0, 1]),
                                  (5.8, "NUMA 1", "32-63, 96-127", [2, 3])]:
        note(ax, x, 4.15, group, weight="bold", color=INK)
        for i, gpu in enumerate(cards):
            box(ax, x + 2.25 * i, 2.55, 1.65, 0.8, f"GPU {gpu}", accent=bool(x))
        note(ax, x, 1.85, "Within-node pair: NODE")
        note(ax, x, 1.25, f"CPUs {cpu}")
    note(ax, 0, .25, "Each cross-node pair reports SYS. All 12 directed peer checks passed.")


def request(ax):
    panel(ax, "One request through vLLM")
    rows = [(3.5, "API server", "Tokenize and submit"),
            (2.55, "EngineCore / Scheduler", "Choose tokens and assign KV blocks"),
            (1.6, "Worker / ModelRunner", "Build inputs and execute the step"),
            (.65, "Output processor", "Stream the sampled token to the client")]
    for i, (y, owner, job) in enumerate(rows):
        box(ax, 0, y, 3.95, .69, owner, accent=i == 2)
        note(ax, 4.32, y + .345, job)
        if i < len(rows) - 1:
            arrow(ax, 1.97, y, 1.97, y - .24)


def models(ax):
    panel(ax, "Gemma 4 layer structure")
    note(ax, 0, 4.15, "One six-layer attention pattern")
    for i in range(6):
        box(ax, i * 1.55, 3.0, 1.38, .8, "Global" if i == 5 else "Window", i == 5)
    note(ax, 0, 2.2, "31B Dense", weight="bold", color=INK)
    note(ax, 3.25, 2.2, "10 repeats  /  60 layers  /  dense FFN")
    note(ax, 0, 1.42, "26B-A4B MoE", weight="bold", color=INK)
    note(ax, 3.25, 1.42, "5 repeats  /  30 layers  /  MLP + 8 of 128 experts")
    note(ax, 0, .35, "Both models use a 1,024-position sliding window.")


def cache(ax):
    panel(ax, "What survives in KV at token 4,096")
    for y, label, start, color in [(3.08, "25 window layers", .75, GREEN),
                                    (1.77, "5 global layers", 0, RED)]:
        note(ax, 0, y + .22, label)
        ax.add_patch(Rectangle((3.05, y), 6.25, .43, color="#e4e6e5"))
        ax.add_patch(Rectangle((3.05 + 6.25 * start, y), 6.25 * (1 - start), .43,
                               color=color))
    note(ax, 3.05, 1.04, "1")
    note(ax, 7.72, 1.04, "3,073", ha="center")
    note(ax, 9.3, 1.04, "4,096", ha="right")
    note(ax, 0, .24, "26B TP4, BF16: 50 MiB local-window KV + 40 MiB global KV per GPU.")


def parallel(ax):
    panel(ax, "What each rank owns")
    for i, (mode, left, right) in enumerate([
        ("TP", "One layer, shard A", "One layer, shard B"),
        ("PP", "Earlier layers", "Later layers"),
        ("DP", "Replica, request A", "Replica, request B"),
        ("EP", "Expert set A", "Expert set B"),
    ]):
        y = 3.60 - .94 * i
        note(ax, 0, y + .33, mode, weight="bold", color=INK)
        box(ax, 1.02, y, 4.05, .66, left)
        box(ax, 5.39, y, 4.05, .66, right, True)
    note(ax, 0, .22, "Two-rank schematic. TP, DP and EP can share a deployment.")


def expert(ax):
    panel(ax, "A token visits its experts")
    stages = [("Router", "Select 8 expert IDs and their weights"),
              ("Dispatch", "Send hidden rows to the ranks owning the experts"),
              ("Expert GEMMs", "Group rows by expert and evaluate the FFNs"),
              ("Combine", "Return and sum the weighted contributions")]
    for i, (name, detail) in enumerate(stages):
        y = 3.66 - .97 * i
        box(ax, 0, y, 2.65, .66, name, i in (1, 3))
        note(ax, 2.99, y + .33, detail)
        if i < 3:
            arrow(ax, 1.34, y, 1.34, y - .28)
    note(ax, 0, .18, "One destination rank may own multiple selected experts.")


def handoff(ax):
    panel(ax, "NIXL host-staged KV handoff")
    for x, label in [(1.02, "Client"), (4.63, "Prefill TP2"), (8.23, "Decode TP2")]:
        note(ax, x, 4.27, label, ha="center", weight="bold", color=INK)
        ax.plot([x, x], [.65, 3.95], lw=.8, color="#bbc3c3", zorder=0)
    for y, a, b, label in [(3.45, 1.02, 4.63, "prompt"),
                           (2.69, 4.63, 1.02, "handoff metadata"),
                           (1.92, 1.02, 8.23, "prompt + remote block handles"),
                           (1.15, 4.63, 8.23, "registered KV blocks")]:
        arrow(ax, a, y, b, y)
        note(ax, (a + b) / 2, y + .23, label, ha="center", fontsize=9)
    note(ax, 0, .25, "Decode used 601 external tokens and recomputed zero on each of three runs.")


def split(ax):
    panel(ax, "A/F split in one synthetic layer")
    for x, titles in [(0, ("A0: sequence 0", "A1: sequence 1")),
                      (6.62, ("F0: expert 0", "F1: expert 1"))]:
        for i, title in enumerate(titles):
            box(ax, x, 3.00 - 1.29 * i, 3.05, .75, title, bool(x))
    for left in (3.40, 2.10):
        for right in (3.40, 2.10):
            arrow(ax, 3.11, left, 6.57, right, two_way=True)
    note(ax, 0, 1.02, "Forward: pack hidden rows by expert. Return: restore their original order.")
    note(ax, 0, .27, "2 sequences × 128 tokens × 512 BF16 values = 256 KiB each way.")


def sheet(filename, functions):
    fig, axes = plt.subplots(2, 2, figsize=(15.2, 7.8))
    fig.subplots_adjust(left=.04, right=.99, top=.92, bottom=.04, hspace=.30, wspace=.13)
    for ax, draw in zip(axes.flat, functions, strict=True):
        draw(ax)
    fig.savefig(OUTPUT / filename, dpi=130, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sheet("topology-request-cache.png", [topology, request, models, cache])
    sheet("parallel-experts-handoffs.png", [parallel, expert, handoff, split])
