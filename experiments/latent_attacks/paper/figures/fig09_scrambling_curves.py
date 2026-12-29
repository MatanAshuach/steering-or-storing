"""Figure 9: excess and raw energy share against the fraction of scrambled training targets.

  python fig09_scrambling_curves.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
FIGURES = HERE.parents[3] / "figures"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3de", "#ffffff"
BLUE = "#2a78d6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "legend.frameon": False})
L = json.load(open(HERE / "data" / "scrambling.json"))


def main():
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.7), sharex=True, sharey=True)
    for r, (key, lab) in enumerate([("excess", "excess attack concentration"), ("f", "raw attack energy share")]):
        for c, v in enumerate(L.values()):
            ax = axes[r, c]
            lv = v["levels"]
            x = [q["p"] for q in lv]
            ax.axhline(100, color=GRID, lw=0.9, zorder=0)
            ax.fill_between(x, [100 * q[f"{key}_rel_ci"][0] for q in lv], [100 * q[f"{key}_rel_ci"][1] for q in lv],
                            color=BLUE, alpha=0.16, lw=0, zorder=1)
            ax.plot(x, [100 * q[f"{key}_rel"] for q in lv], color=BLUE, lw=1.8, marker="o", ms=4.0, zorder=3)
            ax.plot(x, [100 * q["iia_rel"] for q in lv], color=INK2, lw=1.2, ls=(0, (3, 2)), marker="o", ms=3.8,
                    mfc=SURF, mew=1.0, zorder=2)
            if r == 0:
                ax.set_title(v["label"], loc="left")
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.set_xlim(-6, 106)
            ax.set_ylim(0, 128)
            ax.set_yticks([0, 25, 50, 75, 100])
            for s in ["top", "right"]:
                ax.spines[s].set_visible(False)
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            if r == 1:
                ax.set_xlabel("training targets scrambled (%)")
            if c == 0:
                ax.set_ylabel(f"{'excess' if r == 0 else 'raw share'}\n% of unscrambled value")
    h = [Line2D([], [], color=BLUE, lw=1.8, marker="o", ms=4.0),
         Line2D([], [], color=INK2, lw=1.2, ls=(0, (3, 2)), marker="o", ms=3.8, mfc=SURF, mew=1.0)]
    fig.legend(h, ["attack concentration in the retrained DAS subspace (top: beyond matched controls; bottom: raw)",
                   "interchange accuracy"], loc="lower center", ncol=2, fontsize=6.8, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIGURES / "fig09_scrambling_curves.pdf", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
