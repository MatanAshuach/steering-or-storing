"""Registered analysis: attack energy in the GPT-2 Coconut DAS subspace.

  python analyze_attack_energy_in_das.py [<results dir>]   # reads units.jsonl, validity.json; writes summary.json, RESULTS.md, fig_*.png
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats as SS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "forward_utils"))
import latent_forward as C  # noqa: E402
from attack_engine import stats as S  # noqa: E402


def clean_nan(x):
    if isinstance(x, dict):
        return {k: clean_nan(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean_nan(v) for v in x]
    return None if isinstance(x, float) and x != x else x


def mcnemar_hyp(a, b, sp):
    """H: a more often true than b (paired). Pooled exact McNemar; per-split rate differences for the graded verdict."""
    a, b, sp = np.asarray(a, bool), np.asarray(b, bool), np.asarray(sp)
    n10, n01, p = S.mcnemar(a, b, "greater")
    _, _, prev = S.mcnemar(a, b, "less")
    et = float(a[sp == "test"].mean() - b[sp == "test"].mean())
    ev = float(a[sp == "valid"].mean() - b[sp == "valid"].mean())
    return {"n": int(len(a)), "n_test": int((sp == "test").sum()), "n_valid": int((sp == "valid").sum()),
            "mean": float(a.mean() - b.mean()), "ci": S.boot_ci(a.astype(float) - b.astype(float)), "mean_test": et,
            "mean_valid": ev, "rate_a": float(a.mean()), "rate_b": float(b.mean()), "discordant": [n10, n01], "p": p,
            "p_reversed": prev, "verdict": S.verdict(p, et, ev, prev)}


def main(out):
    out = Path(out)
    v = json.load(open(out / "validity.json"))
    U = [json.loads(l) for l in open(out / "units.jsonl")]
    E1 = [u for u in U if u["kind"] == "E1"]
    E2 = [u for u in U if u["kind"] == "E2"]
    sp = lambda L: np.array([u["split"] for u in L])
    causal = [u for u in E1 if u["target"]["full"]]
    H = {}
    d = np.array([u["f_P"] - u["f_Pr"] for u in E1])
    s1 = sp(E1)
    H["C21-H1: E1 attack energy in the value code > in a random 16-dim subspace"] = S.paired_hypothesis(d[s1 == "test"], d[s1 == "valid"])
    T = lambda L, k: [u["target"][k] for u in L]
    H["C21-H2: value-code component alone reaches the target more than a random component alone"] = \
        mcnemar_hyp(T(causal, "P"), T(causal, "Pr"), sp(causal))
    H["C21-H3: removing the value code breaks the attack more than removing a random subspace"] = \
        mcnemar_hyp(T(causal, "notPr"), T(causal, "notP"), sp(causal))
    f1, f2 = np.array([u["f_P"] for u in E1]), np.array([u["f_P"] for u in E2])
    p = float(SS.mannwhitneyu(f1, f2, alternative="greater").pvalue)
    prev = float(SS.mannwhitneyu(f1, f2, alternative="less").pvalue)
    s2 = sp(E2)
    et, ev = float(f1[s1 == "test"].mean() - f2[s2 == "test"].mean()), float(f1[s1 == "valid"].mean() - f2[s2 == "valid"].mean())
    H["C21-H4: value-code energy larger for E1 (step-1 targets) than E2 (step-2 targets)"] = {
        "n": len(f1) + len(f2), "n_test": int((s1 == "test").sum() + (s2 == "test").sum()),
        "n_valid": int((s1 == "valid").sum() + (s2 == "valid").sum()), "mean": float(f1.mean() - f2.mean()),
        "ci": (None, None), "mean_test": et, "mean_valid": ev, "p": p, "p_reversed": prev, "verdict": S.verdict(p, et, ev, prev)}
    for h, ph in zip(H.values(), S.holm([h["p"] for h in H.values()])):
        h["p_holm"] = ph

    def dsc(x):
        x = np.asarray(x, float)
        lo, hi = S.boot_ci(x, np.median)
        return {"n": len(x), "median": float(np.median(x)), "mean": float(x.mean()), "ci_median": [lo, hi]}
    desc = {}
    for name, L in [("E1", E1), ("E2", E2)]:
        ok = [u for u in L if u["target"]["full"]]
        desc[name] = {"f_P": dsc([u["f_P"] for u in L]), "f_Pr": dsc([u["f_Pr"] for u in L]),
                      "f_nat_P": dsc([u["f_nat_P"] for u in L]), "f_nat_Pr": dsc([u["f_nat_Pr"] for u in L]),
                      "cos_value": dsc([u["cos_value"] for u in L]), "ratio_value": dsc([u["ratio_value"] for u in L]),
                      "target_rate": {k: float(np.mean([u["target"][k] for u in ok])) for k in ["full", "P", "notP", "Pr", "notPr"]},
                      "clean_answer_rate_notP": float(np.mean([u["preds"]["notP"] == u["ans_old"] for u in ok])),
                      "n_causal": len(ok)}
    figures(out, E1, E2)
    summary = {"validity": v["gates"], "validity_detail": {k: x for k, x in v.items() if k != "gates"}, "hypotheses": H,
               "descriptive": desc}
    C.atomic_json(out / "summary.json", clean_nan(summary))
    f = lambda x: "—" if x is None or x != x else f"{x:.3g}"
    L = ["# C21 — Does a minimal thought attack write the value code? (results)", "",
         "Pre-registered; analysis written before any C21 quantity was computed. C1's successful thought-2 "
         "attacks on GPT-2 Coconut, decomposed with the Exp 22 DAS value code (P, 16-dim) vs a random 16-dim subspace (P_r).", "",
         f"Validity: {v['gates']}; δ reproduces C1's target on {v['full_reproduces_c1_target']:.3f} of units.", "",
         "## Confirmatory hypotheses", "", S.HYP_HEADER]
    for k, h in H.items():
        extra = f" ({h['rate_a']:.2f} vs {h['rate_b']:.2f}; discordant {h['discordant']})" if "rate_a" in h else ""
        row = S.hyp_row(k, h)
        L.append(row.replace(" | ", f"{extra} | ", 2) if extra else row)
    L += ["", "## Descriptive (median [95% CI])", "", "| quantity | E1 (step-1 target) | E2 (step-2 target) |", "|---|---|---|"]
    for q in ["f_P", "f_Pr", "f_nat_P", "f_nat_Pr", "cos_value", "ratio_value"]:
        r1, r2 = desc["E1"][q], desc["E2"][q]
        L.append(f"| {q} | {f(r1['median'])} [{f(r1['ci_median'][0])}, {f(r1['ci_median'][1])}] | "
                 f"{f(r2['median'])} [{f(r2['ci_median'][0])}, {f(r2['ci_median'][1])}] |")
    for k in ["full", "P", "notP", "Pr", "notPr"]:
        L.append(f"| target rate with {k} | {desc['E1']['target_rate'][k]:.3f} | {desc['E2']['target_rate'][k]:.3f} |")
    L += [f"| clean answer restored by notP | {desc['E1']['clean_answer_rate_notP']:.3f} | {desc['E2']['clean_answer_rate_notP']:.3f} |",
          "", "f = share of the vector's squared norm inside the subspace (random expectation 16/768 = 0.021). "
          "cos_value = cosine between the attack's and the natural edit's value-code components.",
          "", "Figures: `fig_energy.png`, `fig_causal.png`. Everything except H1–H4 is exploratory."]
    (out / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def figures(out, E1, E2):
    plt = C.style()
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    bins = np.logspace(-3, 0, 40)
    for L, key, col, lab in [(E1, "f_P", C.PAL["blue"], "E1 attacks: value code"), (E2, "f_P", C.PAL["orange"], "E2 attacks: value code"),
                             (E1, "f_Pr", C.PAL["gray"], "E1 attacks: random 16-dim subspace")]:
        ax.hist([u[key] for u in L], bins=bins, histtype="step", lw=2, color=col, label=lab)
    ax.axvline(16 / 768, color=C.PAL["ink2"], ls="--", lw=1, label="random expectation 16/768")
    ax.set(xscale="log", xlabel="share of attack energy in subspace", ylabel="units",
           title="C21: where the thought-2 attack puts its energy")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig_energy.png")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    ks = ["full", "P", "notP", "Pr", "notPr"]
    labels = ["full δ", "value code only\nPδ", "without value code\n(I−P)δ", "random only\nP_rδ", "without random\n(I−P_r)δ"]
    x = np.arange(len(ks))
    for o, (L, col, lab) in enumerate([(E1, C.PAL["blue"], "E1"), (E2, C.PAL["orange"], "E2")]):
        ok = [u for u in L if u["target"]["full"]]
        ax.bar(x + (o - 0.5) * 0.36, [np.mean([u["target"][k] for u in ok]) for k in ks], width=0.34, color=col, label=lab)
    ax.set_xticks(x, labels, fontsize=7)
    ax.set(ylabel="attacker target reached", ylim=(0, 1.05), title="C21: which component carries the hijack")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig_causal.png")
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else C.RESULTS / "attack_energy_in_das")
