"""Registered analysis of scrambled-target DAS subspaces in CODI-GPT-2 and Llama-3.2-1B Coconut.

  python analyze_scrambled_target_das_codi_llama.py [OUT]      # writes results/scrambled_target_das_codi_llama/{RESULTS.md,summary.json}
"""
import glob
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "forward_utils"))
import latent_forward as C  # noqa: E402
from attack_engine import stats as S  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else C.RESULTS / "scrambled_target_das_codi_llama"
MODELS = ["codi", "llama"]
SERIES = {"a": ["a0", "a25", "a50", "a75", "a100"], "b": ["b0", "b25", "b50", "b75", "b100"]}
P = [0.0, 0.25, 0.5, 0.75, 1.0]
NAMES = [n for s in SERIES.values() for n in s]


def jl(pattern):
    return [json.loads(l) for f in sorted(glob.glob(str(pattern))) for l in open(f)]


def excess(r, k):
    c = (r.get("gm") or {}).get(k)
    if not c or not c["feasible"] or not c["model_ok"] or len(c["shares"]) < 2:
        return None
    return r["f"][k] - float(np.mean(c["shares"]))


def slope(xs, ys):
    pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
    if len(pts) < 3:
        return None
    x, y = np.array(pts).T
    if np.ptp(x) == 0:
        return None
    return float(np.polyfit(x, y, 1)[0])


def nan_none(x):
    return None if x is None or not np.isfinite(x) else float(x)


def slope_fit(x, y):
    return np.polyfit(x, y, 1) if len(x) >= 3 and np.ptp(x) > 0 else [None, None]


def gates(m, info, rows):
    d = OUT / m
    g = {"orth_err_max": max(i["orth_err"] for i in info.values()), "gm_questions": len({r["qid"] for r in rows if "gm" in r}),
         "units": len(rows)}
    for ser, names in SERIES.items():
        full = {e["idx"]: e["scram_from"] for e in json.load(open(d / f"scramble_{names[-1]}.json"))}
        prev = set()
        for name, p in zip(names, P):
            sm = json.load(open(d / f"scramble_{name}.json"))
            sc = {e["idx"] for e in sm if e["idx"] != e["scram_from"]}
            g[f"{name}_size_ok"] = len(sc) == math.ceil(p * len(sm))
            g[f"{name}_matches_full_derangement"] = all(full[e["idx"]] == e["scram_from"] for e in sm if e["idx"] in sc)
            g[f"{name}_no_same_answer"] = all(e["ans_true"] != e["ans_assigned"] for e in sm if e["idx"] in sc)
            g[f"{name}_nested"] = prev <= sc
            prev = sc
    g["passed"] = (g["orth_err_max"] < 1e-5 and g["gm_questions"] == 60
                   and all(v for k, v in g.items() if k.endswith(("_ok", "_derangement", "_answer", "_nested"))))
    return g


def analyse(m):
    rows = jl(OUT / m / "shares_s*of*.jsonl")
    info = {n: json.load(open(OUT / m / f"das_{n}.json")) for n in NAMES}
    iia = {n: info[n]["dev_iia"] for n in NAMES}
    xs = [iia[n] for n in NAMES]
    for r in rows:
        r["ex"] = {n: excess(r, n) for n in NAMES}
        r["slope_f"] = slope(xs, [r["f"][n] for n in NAMES])
        r["slope_ex"] = slope(xs, [r["ex"][n] for n in NAMES]) if "gm" in r else None

    def qlevel(key):
        g, sp = defaultdict(list), {}
        for r in rows:
            if r[key] is not None:
                g[r["qid"]].append(r[key])
                sp[r["qid"]] = r["split"]
        out = {"test": [], "valid": []}
        for q, v in g.items():
            out[sp[q]].append(float(np.mean(v)))
        return out

    H = {f"C44B-H1-{m}: slope of excess-over-own-GM on IIA > 0": qlevel("slope_ex"),
         f"C44B-H2-{m}: slope of raw energy share on IIA > 0": qlevel("slope_f")}
    per = {}
    for s, names in SERIES.items():
        for n, p in zip(names, P):
            ex = [r["ex"][n] for r in rows if r["ex"][n] is not None]
            per[n] = {"series": s, "p": p, "iia": iia[n], "f": float(np.mean([r["f"][n] for r in rows])),
                      "excess": float(np.mean(ex)) if ex else None, "n_excess": len(ex),
                      "overlap": float(np.mean([r["overlap"][n] for r in rows]))}
    ok = [n for n in NAMES if per[n]["excess"] is not None]
    fit = slope_fit([per[n]["iia"] for n in ok], [per[n]["excess"] for n in ok])
    desc = {"per_subspace": per, "manipulation_spearman_iia_vs_p": {s: nan_none(spearmanr(P, [iia[n] for n in SERIES[s]]).correlation) for s in SERIES},
            "iia_range": [min(xs), max(xs)], "fit_excess_on_iia": {"slope": fit[0] and float(fit[0]), "intercept": fit[1] and float(fit[1])}}
    return H, gates(m, info, rows), desc


def main():
    H, G, D = {}, {}, {}
    for m in MODELS:
        h, G[m], D[m] = analyse(m)
        H.update(h)
    H = {k: S.paired_hypothesis(v["test"], v["valid"]) for k, v in H.items()}
    for k, p in zip(H, S.holm([h["p"] for h in H.values()])):
        H[k]["p_holm"] = p
    C.atomic_json(OUT / "summary.json", {"gates": G, "hypotheses": H, "descriptive": D})
    fm = lambda x: "—" if x is None else f"{x:.3g}"
    L = ["# C44 Stage B — fidelity by design in CODI-GPT-2 and Llama-1B Coconut (results)", "",
         "Pre-registered. Validity gates passed: "
         + "; ".join(f"{m} **{G[m]['passed']}**" for m in MODELS) + ".", "", "```", json.dumps(G, indent=1), "```", "",
         "## Confirmatory (per-unit slope on measured IIA, question-level, Holm over the four)", "", S.HYP_HEADER]
    L += [S.hyp_row(k, h) for k, h in H.items()]
    for m in MODELS:
        d = D[m]
        L += ["", f"## {m}: per subspace (descriptive)", "",
              "| series | p | subspace | dev IIA | mean energy share f | mean excess over own GM (n) | overlap with original code |",
              "|---|---|---|---|---|---|---|"]
        L += [f"| {v['series']} | {v['p']} | {n} | {fm(v['iia'])} | {fm(v['f'])} | {fm(v['excess'])} ({v['n_excess']}) | {fm(v['overlap'])} |"
              for n, v in d["per_subspace"].items()]
        L += ["", f"Manipulation check (Spearman of IIA on p): "
              + "; ".join(f"series {s} {fm(v)}" for s, v in d["manipulation_spearman_iia_vs_p"].items())
              + f". IIA range {fm(d['iia_range'][0])}–{fm(d['iia_range'][1])}. Fit over the 10 subspaces, mean excess = "
              f"{fm(d['fit_excess_on_iia']['intercept'])} + {fm(d['fit_excess_on_iia']['slope'])} × IIA (descriptive)."]
    L += ["", "Every code keeps its last epoch (Amendment 1). Stage A (GPT-2 Coconut) is in `results/scrambled_target_das/`.", ""]
    (OUT / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
