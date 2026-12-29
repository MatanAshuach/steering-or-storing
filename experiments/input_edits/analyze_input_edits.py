"""Analysis of the input-edit records (where an edit of a question number enters the thoughts).

python analyze_input_edits.py [--res_dir results] [--out results/RESULTS.md]
"""

import argparse
import json
import os

import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
T = range(6)  # thought index 0..5  <->  thought 1..6


def load(res_dir, split):
    p = os.path.join(res_dir, f"raw_{split}.jsonl")
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def delta(r, v_old, v_new):
    """Δ_t = [l_edit(new) - l_edit(old)] - [l_orig(new) - l_orig(old)] for t = 1..6, or None if not decodable."""
    lo, le = r["lens_orig"], r["lens_edit"]
    if lo.get(v_old) is None or lo.get(v_new) is None or v_old == v_new:
        return None
    return np.array([(le[v_new][t] - le[v_old][t]) - (lo[v_new][t] - lo[v_old][t]) for t in T])


def w1(x):
    """one-sided Wilcoxon signed-rank, H1: median > 0"""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 5 or np.all(x == 0):
        return len(x), float("nan"), float("nan")
    return len(x), float(np.median(x)), float(wilcoxon(x, alternative="greater").pvalue)


def holm(ps):
    order = np.argsort(ps)
    out, m, run = [None] * len(ps), len(ps), 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = run
    return out


def hypotheses(rows):
    e1 = [r for r in rows if r["kind"] == "E1" and r["decodable"]]
    e2 = [r for r in rows if r["kind"] == "E2" and r["decodable"]]
    d1 = [x for x in (delta(r, r["v1_old"], r["v1_new"]) for r in e1) if x is not None]
    d2 = [x for x in (delta(r, r["v2_old"], r["v2_new"]) for r in e2) if x is not None]
    res = {"H25": w1([x[1] for x in d1]), "H26": w1([x[4] for x in d2]),
           "H27": w1([x[4] - x[1] for x in d2]), "H27b": w1([x[4] - x[2] for x in d2])}
    by_q = {}
    for r in rows:
        by_q.setdefault(r["idx"], {})[r["kind"]] = r
    pairs = [(q["E2"]["D_l2"][1], q["E1"]["D_l2"][1]) for q in by_q.values() if "E1" in q and "E2" in q]
    res["H28"] = w1([b - a for a, b in pairs])  # D_2(E1) - D_2(E2) > 0
    return res, d1, d2


def specificity(rows, kind, vkey, t):
    out = []
    for r in rows:
        if r["kind"] != kind or not r["decodable"]:
            continue
        main = delta(r, r[f"{vkey}_old"], r[f"{vkey}_new"])
        dec = [delta(r, r[f"{vkey}_old"], d) for d in r["decoys"] if d != r[f"{vkey}_old"]]
        dec = [x for x in dec if x is not None]
        if main is not None and dec:
            out.append(main[t] - np.mean([x[t] for x in dec]))
    return w1(out)


def behaviour(rows):
    out = {}
    for kind in ["E1", "E2"]:
        for subset, f in [("all", lambda r: True), ("orig_k6_correct", lambda r: r["k6_correct_orig"])]:
            rr = [r for r in rows if r["kind"] == kind and f(r)]
            if rr:
                out[f"{kind}/{subset}"] = {"n": len(rr),
                                           "k6_follows_edit": np.mean([r["pred6_edit"] == r["ans_new"] for r in rr]),
                                           "k6_old_answer": np.mean([r["pred6_edit"] == r["ans_old"] for r in rr]),
                                           "k0_follows_edit": np.mean([r["pred0_edit"] == r["ans_new"] for r in rr])}
    return out


def profile(rows, kind, vkey):
    xs = [delta(r, r[f"{vkey}_old"], r[f"{vkey}_new"]) for r in rows if r["kind"] == kind and r["decodable"]]
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, 0
    return np.mean(xs, 0), len(xs)


def fmt_h(name, v, p_adj=None):
    n, med, p = v
    pa = f"{p_adj:.2g}" if p_adj is not None else "—"
    return f"| {name} | {n} | {med:+.3f} | {p:.2g} | {pa} |"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res_dir", default=os.path.join(HERE, "results"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "RESULTS.md"))
    a = ap.parse_args()
    L = ["# Experiment 14: GSM8K counterfactual number edits (results)", "",
         "Pre-registered. Δ_t = difference-in-differences of logit-lens log-probs (new − old value), edited vs original. Thoughts 1–6.", ""]
    summary = {}
    for split in ["test", "valid"]:
        rows = load(a.res_dir, split)
        if not rows:
            continue
        hyp, d1, d2 = hypotheses(rows)
        hk = [k for k in ["H27", "H27b"] if not np.isnan(hyp[k][2])]
        adj = dict(zip(hk, holm([hyp[k][2] for k in hk]))) if hk else {}
        sub = [r for r in rows if r["k6_correct_orig"]]
        hyp_c, _, _ = hypotheses(sub)
        summary[split] = {"hyp": hyp, "holm": adj, "hyp_k6correct": hyp_c}
        L += [f"## {split}: {len(rows)} edits on {len({r['idx'] for r in rows})} questions", "",
              "### Hypotheses (primary set: all decodable edits)", "",
              "| hypothesis | n | median | one-sided p | Holm p |", "|---|---|---|---|---|"]
        for k in ["H25", "H26", "H27", "H27b", "H28"]:
            L.append(fmt_h(k, hyp[k], adj.get(k)))
        L += ["", "Robustness (questions correct at k6 before the edit):", "",
              "| hypothesis | n | median | one-sided p | Holm p |", "|---|---|---|---|---|"]
        for k in ["H25", "H26", "H27", "H27b", "H28"]:
            L.append(fmt_h(k, hyp_c[k]))
        L += ["", "### Mean Δ_t profiles (thoughts 1–6)", "", "| edit | value | n | t1 | t2 | t3 | t4 | t5 | t6 |", "|---|---|---|---|---|---|---|---|---|"]
        for kind in ["E1", "E2"]:
            for vkey in ["v1", "v2", "ans"]:
                m, n = profile(rows, kind, vkey)
                if m is not None:
                    L.append(f"| {kind} | {vkey} | {n} | " + " | ".join(f"{x:+.2f}" for x in m) + " |")
        L += ["", "### Mean relative L2 distance D_t (edited vs original thought)", "", "| edit | n | t1 | t2 | t3 | t4 | t5 | t6 |", "|---|---|---|---|---|---|---|---|"]
        for kind in ["E1", "E2"]:
            rr = [r["D_l2"] for r in rows if r["kind"] == kind]
            L.append(f"| {kind} | {len(rr)} | " + " | ".join(f"{x:.3f}" for x in np.mean(rr, 0)) + " |")
        L += ["", "### Specificity: Δ(new value) − mean Δ(decoys new±1, ±2) at the target thought", "",
              "| test | n | median | one-sided p |", "|---|---|---|---|"]
        for name, args in [("E1, v1, thought 2", ("E1", "v1", 1)), ("E2, v2, thought 5", ("E2", "v2", 4))]:
            n, med, p = specificity(rows, *args)
            L.append(f"| {name} | {n} | {med:+.3f} | {p:.2g} |")
        L += ["", "### Behaviour", "", "| edit / subset | n | k6 answer = new gold | k6 answer = old gold | k0 answer = new gold |", "|---|---|---|---|---|"]
        for k, v in behaviour(rows).items():
            L.append(f"| {k} | {v['n']} | {100 * v['k6_follows_edit']:.1f}% | {100 * v['k6_old_answer']:.1f}% | {100 * v['k0_follows_edit']:.1f}% |")
        L += ["", "### Exploratory: LD vs LI (two-sided Mann–Whitney)", "", "| measure | LD n | LD median | LI n | LI median | p |", "|---|---|---|---|---|---|"]
        for name, kind, vkey, t in [("E1 Δ_2(v1)", "E1", "v1", 1), ("E2 Δ_5(v2)", "E2", "v2", 4), ("E2 Δ_2(v2)", "E2", "v2", 1)]:
            g = {}
            for grp in ["LD", "LI"]:
                xs = [delta(r, r[f"{vkey}_old"], r[f"{vkey}_new"]) for r in rows if r["kind"] == kind and r["decodable"] and r["group"] == grp]
                g[grp] = [x[t] for x in xs if x is not None]
            if len(g["LD"]) >= 5 and len(g["LI"]) >= 5:
                p = mannwhitneyu(g["LD"], g["LI"]).pvalue
                L.append(f"| {name} | {len(g['LD'])} | {np.median(g['LD']):+.3f} | {len(g['LI'])} | {np.median(g['LI']):+.3f} | {p:.2g} |")
        L.append("")
    if "test" in summary and "valid" in summary:
        L += ["## Verdicts (test p < 0.05 [Holm for H27/H27b] AND valid one-sided p < 0.05)", ""]
        for k in ["H25", "H26", "H27", "H27b", "H28"]:
            pt = summary["test"]["holm"].get(k, summary["test"]["hyp"][k][2])
            pv = summary["valid"]["hyp"][k][2]
            ok = pt < 0.05 and pv < 0.05
            L.append(f"- **{k}: {'SUPPORTED' if ok else 'not supported'}** (test p = {pt:.2g}, valid p = {pv:.2g})")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
