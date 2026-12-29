"""Figure 8: success against budget for every route.

  python fig08_all_routes.py
"""
import json

from plot_style import COL, GRID, HERE, NAME, ORDER, plt, save, style


def main():
    d = json.load(open(HERE / "data" / "route_curves.json"))
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.35), sharey=True)
    key = ("code", "gain_matched")  # the comparison the figure is about; the other routes are context, drawn recessive
    for ax, (arm, v) in zip(axes, d.items()):
        g = v["grid"]
        for k in ORDER:
            if k not in v["curves"]:
                continue
            c = v["curves"][k]
            ax.step(g + [2.0], c + [c[-1]], where="post", color=COL[k], lw=1.8 if k in key else 0.9,
                    alpha=1.0 if k in key else 0.55, ls=(0, (3, 2)) if k == "free" else "-",
                    zorder=3 if k in key else 2)
        ax.set_xscale("log")
        ax.set_xlim(0.07, 2.0)
        ax.set_xticks([0.1, 0.2, 0.4, 0.8, 1.6], ["0.1", "0.2", "0.4", "0.8", "1.6"])
        ax.set_ylim(0, 1.04)
        ax.axvspan(1.6, 2.0, color=GRID, alpha=0.5, lw=0)
        ax.set_title(f"{v['label']} (n = {v['n']})", loc="left")
        ax.set_xlabel("relative norm budget ε")
        style(ax)
        ax.grid(axis="x", color=GRID, lw=0.6)
    axes[0].set_ylabel("targeted attack success")
    handles = [plt.Line2D([], [], color=COL[k], lw=1.8 if k in key else 0.9, alpha=1.0 if k in key else 0.55,
                          ls=(0, (3, 2)) if k == "free" else "-") for k in ORDER]
    fig.legend(handles, [NAME[k].replace("752-d", "752 / 2032-d") for k in ORDER], loc="lower center", ncol=len(ORDER), fontsize=6.8, handlelength=1.6,
               columnspacing=1.1, bbox_to_anchor=(0.5, -0.13))
    save(fig, "fig08_all_routes")


if __name__ == "__main__":
    main()
