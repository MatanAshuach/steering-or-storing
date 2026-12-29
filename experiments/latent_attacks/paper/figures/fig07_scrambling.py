"""Figure 7: interchange accuracy and excess concentration before and after scrambling the DAS training targets.

  python fig07_scrambling.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
FIGURES = HERE.parents[3] / "figures"
INK, INK2, GRID, SURF, BLUE, GREY = "#0b0b0b", "#52514e", "#e4e3de", "#ffffff", "#2a78d6", "#8a8984"
W = 3.03  # ACL \columnwidth in inches
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "savefig.facecolor": SURF, "legend.frameon": False})
SHORT = {"GPT-2 Coconut": "GPT-2 Coconut", "CODI-GPT-2": "CODI-GPT-2", "Llama-3.2-1B Coconut": "Llama"}
L = json.load(open(HERE / "data" / "scrambling.json"))
ROWS = []
for v in L.values():
    e = v["levels"][-1]
    assert e["p"] == 100
    ROWS.append(dict(name=SHORT[v["label"]], iia=100 * e["iia_rel"], exc=100 * e["excess_rel"],
                     ci=[100 * c for c in e["excess_rel_ci"]]))
EXC, IIA = "Excess attack concentration", "Interchange accuracy"


def main():
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.35), sharey=True)
    fig.subplots_adjust(left=0.165, right=0.885, top=0.72, bottom=0.2, wspace=0.5)
    for ax, r in zip(axes, ROWS):
        ax.axhline(100, color=GRID, lw=0.8, zorder=0)
        ax.plot([0, 1], [100, r["exc"]], color=BLUE, lw=2.0, marker="o", ms=4.6, zorder=3)
        ax.plot([1, 1], r["ci"], color=BLUE, lw=1.1, zorder=2)
        ax.plot([0, 1], [100, r["iia"]], color=GREY, lw=1.7, ls=(0, (3, 1.6)), marker="o", ms=4.4, mfc=SURF,
                mew=1.2, zorder=3)
        ax.text(1.13, r["exc"], f"{r['exc']:.0f}%", va="center", fontsize=7.6, color=BLUE)
        ax.text(1.13, r["iia"], f"{r['iia']:.0f}%", va="center", fontsize=7.6, color=INK2)
        ax.set_title(r["name"], fontsize=8.2, pad=4)
        ax.set_xlim(-0.3, 1.3)
        ax.set_xticks([0, 1], ["Before", "After"], fontsize=7.4)
        ax.set_ylim(0, 128)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.tick_params(axis="y", labelsize=7.2)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("% of value before", fontsize=7.6)
    fig.text(0.525, 0.02, "DAS retrained on fully scrambled targets", ha="center", fontsize=7.4, color=INK2)
    fig.legend([plt.Line2D([], [], color=BLUE, lw=2.0, marker="o", ms=4.6),
                plt.Line2D([], [], color=GREY, lw=1.7, ls=(0, (3, 1.6)), marker="o", ms=4.4, mfc=SURF, mew=1.2)],
               [EXC + " (95% CI)", IIA], loc="upper left", ncol=1, fontsize=7.6, bbox_to_anchor=(0.14, 1.0),
               handlelength=2.0, handletextpad=0.5, labelspacing=0.25)
    fig.savefig(FIGURES / "fig07_scrambling.pdf", dpi=240)  # no bbox_inches: keeps the exact column width
    plt.close(fig)


if __name__ == "__main__":
    main()
