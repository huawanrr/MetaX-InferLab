"""Plot throughput and latency from the three repeated 31B serving benchmarks."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False})
COLORS = {2:"#15656a",4:"#bb5b33"}


def main():
    fig, axes = plt.subplots(1,2,figsize=(9.2,4.4))
    for tp in (2,4):
        path=ROOT / f"results/raw/baselines/31b-tp{tp}/metrics.json"
        data=json.loads(path.read_text())
        vals=sorted((x for x in data["workloads"] if x["input_len"]==512),key=lambda x:x["concurrency"])
        for ax,key,unit in zip(axes,["output_throughput","p50_ttft_ms"],["Output tokens / second","Time to first token, p50 (ms)"]):
            x=[v["concurrency"] for v in vals]
            y=[v["median_of_repeats"][key] for v in vals]
            ax.plot(x,y,marker="o",color=COLORS[tp],label=f"TP{tp}",lw=2)
            for i,v in enumerate(vals):
                ax.scatter([x[i]]*len(v["samples"]),[s[key] for s in v["samples"]],s=11,color=COLORS[tp],alpha=.45)
                offset = -16 if key == "output_throughput" and tp == 2 else 10
                ax.annotate(f"{y[i]:.1f}",(x[i],y[i]),xytext=(0,offset),textcoords="offset points",
                            ha="center",fontsize=9,color=COLORS[tp])
            ax.set_ylabel(unit);ax.set_xlabel("Client concurrency");ax.set_xticks([1,4]);ax.set_xlim(.45,4.55)
            ax.grid(axis="y",alpha=.18)
    for ax in axes: ax.set_ylim(0,ax.get_ylim()[1]*1.13)
    axes[0].legend(frameon=False,ncol=2,loc="upper left")
    fig.suptitle("Gemma 4 31B on C500",x=.08,ha="left",fontweight="bold",fontsize=17)
    fig.text(.08,.865,"BF16   /   512 input + 128 output tokens   /   12 requests per round, 3 rounds",fontsize=10,color="#414b50")
    fig.subplots_adjust(left=.09,right=.97,bottom=.16,top=.77,wspace=.36)
    dst=ROOT/"results/figures/31b-tp-scaling.png"
    dst.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(dst,dpi=160,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
