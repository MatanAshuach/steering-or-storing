"""Figure 10: transplants from another problem that yield the answer computed with the donor's value.

  python fig10_transplant_rates.py
"""
import json

from plot_style import COL, HERE, INK, plt, save, style


def main():
    rates = json.load(open(HERE / "data" / "transplant.json"))
    iia = json.load(open(HERE / "data" / "interchange.json"))
    order = sorted(iia, key=lambda k: -iia[k]["atk"]["mean"])  # the order of Figure 5
    d = {k: rates[k] for k in order}
    fig, ax = plt.subplots(figsize=(3.35, 2.0))
    keys = [("das", COL["code"], "DAS subspace"), ("atk", "#c62828", "attack-derived subspace")]
    w = 0.32
    for i, v in enumerate(d.values()):
        for j, (k, c, _) in enumerate(keys):
            x = i + (j - 0.5) * (w + 0.03)
            ax.bar(x, v[k]["mean"], w, color=c, linewidth=0, zorder=2)
            ax.plot([x, x], v[k]["ci"], color=INK, lw=0.7, zorder=3)
            ax.text(x, v[k]["ci"][1] + 0.03, f"{v[k]['mean']:.0%}", ha="center", va="bottom", fontsize=7, color=INK)
    tick = {"GPT-2 Coconut": "GPT-2\nCoconut", "CODI-GPT-2": "CODI-\nGPT-2", "CODI-GPT-2 + SIM-CoT": "CODI-GPT-2\n+ SIM-CoT",
            "Llama-3.2-1B Coconut": "Llama-3.2-1B\nCoconut"}
    ax.set_xticks(range(len(d)), [tick[v["label"]] for v in d.values()], fontsize=6.3)  # four groups in one column
    ax.set_ylabel("answer computed with\nthe donor's value")
    ax.set_ylim(0, 1.0)
    ax.set_xlim(-0.5, len(d) - 0.5)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, c, _ in keys], [l for _, _, l in keys], loc="upper right",
              fontsize=6.6, handlelength=1.0)
    style(ax)
    save(fig, "fig10_transplant_rates")


if __name__ == "__main__":
    main()
