"""Figure 3: share of the edit's energy in the DAS subspace, its matched controls and random subspaces.

  python fig03_energy_shares.py
"""
import json

from schematic_style import CODE, FIGURES, GM, GRID, HERE, INK, INK2, RAND, plt

SHARES = json.load(open(HERE / "data" / "energy_shares.json"))


def main():
    fig, ia = plt.subplots(figsize=(3.35, 2.35))
    keys = [("random16", RAND, "random 16 dims"), ("gain_matched", GM, "matched control (16 dims)"),
            ("code", CODE, "DAS subspace (16 dims)")]
    wb = 0.27
    for i, v in enumerate(SHARES.values()):
        for j, (key, c, _) in enumerate(keys):
            s = v[key]
            x = i + (j - 1) * (wb + 0.03)
            ia.bar(x, s["mean"], wb, color=c, linewidth=0, zorder=2)
            ia.plot([x, x], s["ci"], color=INK, lw=0.7, zorder=3)
        ratio = v["code"]["mean"] / v["gain_matched"]["mean"]
        ia.text(i + (wb + 0.03) / 2, v["code"]["ci"][1] + 0.015, f"{ratio:.1f}×", ha="center", va="bottom",
                fontsize=7.6, fontweight="bold")
    ia.set_xticks(range(3), ["GPT-2\nCoconut", "CODI-\nGPT-2", "Llama-3.2-1B\nCoconut"], fontsize=7, linespacing=1.05)
    ia.set_yticks([0, 0.1, 0.2, 0.3, 0.4], ["0", "10%", "20%", "30%", "40%"], fontsize=7)
    ia.set_ylabel("share of the edit's energy", fontsize=7.5)
    ia.set_ylim(0, 0.5)
    ia.set_xlim(-0.55, 2.55)
    ia.tick_params(length=0, pad=2, colors=INK2)
    ia.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    for sp in ["top", "right"]:
        ia.spines[sp].set_visible(False)
    ia.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, c, _ in keys], [l for _, _, l in keys], loc="upper right",
              fontsize=6.6, frameon=False, handlelength=1.0)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig03_energy_shares.pdf", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()
