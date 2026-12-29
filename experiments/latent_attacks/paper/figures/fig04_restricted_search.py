"""Figure 4: success against budget for searches confined to the DAS subspace and to its matched controls.

  python fig04_restricted_search.py
"""
import json

import numpy as np

from plot_style import COL, HERE, INK, SURF, plt, save, style


def main():
    """The gap between the DAS route and its matched controls is shaded, and the values at the text's reference budget
    (eps = 0.4) are marked. Every route: Figure 8."""
    d = json.load(open(HERE / "data" / "route_curves.json"))
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.95), sharey=True)
    for i, (ax, v) in enumerate(zip(axes, d.values())):
        g = np.array(v["grid"])
        cd, cm, cf = (np.array(v["curves"][k]) for k in ("code", "gain_matched", "free"))
        ax.plot(g, cf, color=COL["free"], lw=0.8, ls=(0, (3, 2)), zorder=2)
        if "complement" in v["curves"]:
            ax.plot(g, np.array(v["curves"]["complement"]), color=COL["complement"], lw=1.1, zorder=3)
        ax.fill_between(g, cm, cd, color=COL["code"], alpha=0.14, lw=0, zorder=1)
        ax.plot(g, cd, color=COL["code"], lw=2.0, zorder=4)
        ax.plot(g, cm, color=COL["gain_matched"], lw=2.0, zorder=4)
        j = list(g).index(0.4)
        ax.plot([0.4, 0.4], [cm[j], cd[j]], color=INK, lw=0.7, zorder=5)
        # value labels in the free space: DAS to the right, just below its point (clear of the dashed line); matched
        # to the right below its point, or to the left above it when it sits on the floor (CODI)
        lab = [(cd[j], COL["code"], *((0.445, "left", "top", -0.03) if cd[j] - cm[j] > 0.35 else (0.36, "right", "bottom", 0.03))),
               (cm[j], COL["gain_matched"], *((0.36, "right", "bottom", 0.03) if cm[j] < 0.1 else (0.445, "left", "top", -0.02)))]
        for y, c, dx, ha, va, oy in lab:
            ax.scatter(0.4, y, s=14, color=c, edgecolor=SURF, lw=0.6, zorder=6)
            ax.text(dx, y + oy, f"{y:.0%}", ha=ha, va=va, fontsize=6.2, color=INK, fontweight="bold", zorder=6)
        ax.set_xscale("log")
        ax.set_xlim(0.07, 1.7)
        ax.set_xticks([0.1, 0.4, 1.6], ["0.1", "0.4", "1.6"])
        ax.minorticks_off()
        ax.set_ylim(0, 1.06)
        ax.set_yticks([0, 0.5, 1], ["0", "50%", "100%"])
        ax.set_title(v['label'], fontsize=7.5, loc='left', pad=1)
        style(ax)
    axes[0].set_ylabel("target reached", fontsize=7)
    axes[1].set_xlabel("budget ε (fraction of the thought's norm)", fontsize=6.8)
    # one label row above the panels, with the dimension of each route (the complement is 47x / 127x larger)
    hs = [plt.Line2D([], [], color=COL["code"], lw=2.0), plt.Line2D([], [], color=COL["gain_matched"], lw=2.0),
          plt.Line2D([], [], color=COL["complement"], lw=1.1), plt.Line2D([], [], color=COL["free"], lw=0.8, ls=(0, (3, 2)))]
    fig.legend(hs, ["DAS subspace · 16 dims", "matched control · 16 dims", "complement · 752 / 2032 dims",
                    "unrestricted · full space"], loc="upper center", ncol=4, fontsize=6.6, handlelength=1.8,
               columnspacing=1.6, bbox_to_anchor=(0.5, 1.07), frameon=False)
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig04_restricted_search", dpi=240)


if __name__ == "__main__":
    main()
