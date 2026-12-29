"""Figure 5: interchange accuracy of the attack-derived subspace, the DAS subspace and the value-change axes.

  python fig05_attack_derived_interchange.py
"""
import json

from plot_style import COL, HERE, INK, plt, save, style


def main():
    d = json.load(open(HERE / "data" / "interchange.json"))
    d = dict(sorted(d.items(), key=lambda kv: -kv[1]["atk"]["mean"]))  # groups ordered by attack-only accuracy
    fig, ax = plt.subplots(figsize=(3.35, 2.15))
    keys = [("das", COL["code"], "DAS subspace"), ("atk", "#c62828", "attack-derived subspace"),
            ("pca_d", "#c9c8c3", "value-change axes")]
    w = 0.26
    for i, v in enumerate(d.values()):
        for j, (k, c, _) in enumerate(keys):
            x = i + (j - 1) * (w + 0.02)
            ax.bar(x, v[k]["mean"], w, color=c, linewidth=0, zorder=2)
            ax.plot([x, x], v[k]["ci"], color=INK, lw=0.7, zorder=3)
        y = v["atk"]["ci"][1] + 0.03
        dx = 0.05 if v["das"]["ci"][1] > y else 0  # keep the label clear of the DAS error bar
        ax.text(i + dx, y, f"{v['atk']['mean']:.0%}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=INK)
    tick = {"GPT-2 Coconut": "GPT-2\nCoconut", "CODI-GPT-2": "CODI-\nGPT-2", "CODI-GPT-2 + SIM-CoT": "CODI-GPT-2\n+ SIM-CoT",
            "Llama-3.2-1B Coconut": "Llama-3.2-1B\nCoconut"}
    ax.set_xticks(range(len(d)), [tick[v["label"]] for v in d.values()])
    ax.set_ylabel("interchange accuracy")
    ax.set_ylim(0, 1.0)
    ax.set_xlim(-0.5, len(d) - 0.5)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, c, _ in keys], [l for _, _, l in keys], loc="upper right",
              fontsize=6.6, handlelength=1.0)
    style(ax)
    save(fig, "fig05_attack_derived_interchange")


if __name__ == "__main__":
    main()
