"""Registered analysis of scrambled-target DAS subspaces in GPT-2 Coconut.

  python analyze_scrambled_target_das.py      # writes results/scrambled_target_das/{RESULTS.md,summary.json}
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

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else C.RESULTS / "scrambled_target_das"
C40 = C.RESULTS / "das_seeds_and_scrambled"
SERIES = {"A": ["seed23", "a25", "a50", "a75", "scram"], "B": ["seed24", "b25", "b50", "b75", "scram2"]}
P = [0.0, 0.25, 0.5, 0.75, 1.0]
ENDPOINTS = {"seed23", "scram", "seed24", "scram2"}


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
    return float(np.polyfit(x, y, 1)[0])


def gates(info):
    g = {"orth_err_max": max(i["orth_err"] for i in info.values()), "c21_g3": bool(json.load(open(C.RESULTS / "attack_energy_in_das/validity.json"))["gates"]["G3_delta_reproduces_target"])}
    for ser, full in [("A", "scram"), ("B", "scram2")]:
        ref = {e["idx"]: e["scram_from"] for e in json.load(open(C40 / f"scramble_{full}.json"))}
        prev = set()
        for name, p in zip(SERIES[ser][1:4], P[1:4]):
            m = json.load(open(OUT / f"scramble_{name}.json"))
            sc = {e["idx"] for e in m if e["idx"] != e["scram_from"]}
            g[f"{name}_n_scrambled"] = len(sc)
            g[f"{name}_size_ok"] = len(sc) == math.ceil(p * len(m))
            g[f"{name}_matches_c40_derangement"] = all(ref[e["idx"]] == e["scram_from"] for e in m if e["idx"] in sc)
            g[f"{name}_no_same_answer"] = all(e["ans_true"] != e["ans_assigned"] for e in m if e["idx"] in sc)
            g[f"{name}_nested"] = prev <= sc
            prev = sc
    g["passed"] = g["orth_err_max"] < 1e-5 and g["c21_g3"] and all(v for k, v in g.items() if k.endswith(("_ok", "_derangement", "_answer", "_nested")))
    return g


def main():
    new = {r["uid"]: r for r in jl(OUT / "shares_s*of*.jsonl")}
    old = {r["uid"]: r for r in jl(C40 / "shares_s*of*.jsonl")}
    names = [n for s in SERIES.values() for n in s]
    info = {n: json.load(open((C40 if n in ENDPOINTS else OUT) / f"das_{n}.json")) for n in names}
    iia = {n: info[n]["dev_iia"] for n in names}
    rows = []
    for uid, r in new.items():
        o = old[uid]
        f = {n: (o if n in ENDPOINTS else r)["f"][n] for n in names}
        ex = {n: excess(o if n in ENDPOINTS else r, n) for n in names}
        rows.append(dict(uid=uid, qid=r["qid"], split=r["split"], f=f, ex=ex, pilot="gm" in r))
    xs = [iia[n] for n in names]
    for r in rows:
        r["slope_f"] = slope(xs, [r["f"][n] for n in names])
        r["slope_ex"] = slope(xs, [r["ex"][n] for n in names]) if r["pilot"] else None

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

    H = {"C44-H1: slope of excess-over-own-GM on IIA > 0": qlevel("slope_ex"),
         "C44-H2: slope of raw energy share on IIA > 0": qlevel("slope_f")}
    H = {k: S.paired_hypothesis(v["test"], v["valid"]) for k, v in H.items()}
    for k, p in zip(H, S.holm([h["p"] for h in H.values()])):
        H[k]["p_holm"] = p
    g = gates({n: info[n] for n in names if n not in ENDPOINTS})
    per = {n: {"p": P[SERIES[s].index(n)], "series": s, "iia": iia[n], "f": float(np.mean([r["f"][n] for r in rows])),
               "excess": float(np.mean([r["ex"][n] for r in rows if r["ex"][n] is not None])),
               "n_excess": sum(r["ex"][n] is not None for r in rows),
               "overlap": float(np.mean([(old if n in ENDPOINTS else new)[r["uid"]]["overlap"][n] for r in rows]))}
           for s in SERIES for n in SERIES[s]}
    manip = {s: spearmanr(P, [iia[n] for n in SERIES[s]]).correlation for s in SERIES}
    fit = np.polyfit([per[n]["iia"] for n in names], [per[n]["excess"] for n in names], 1)
    C.atomic_json(OUT / "summary.json", {"gates": g, "hypotheses": H, "per_subspace": per, "manipulation_spearman_iia_vs_p": manip,
                                         "pooled_fit_excess_on_iia": {"slope": float(fit[0]), "intercept": float(fit[1])}})
    fm = lambda x: "—" if x is None else f"{x:.3g}"
    L = ["# C44 — fidelity by design: partially scrambled DAS codes (results)", "",
         f"Pre-registered. Units: {len(rows)} E1 ({sum(r['pilot'] for r in rows)} with gain-matched cells). "
         f"Validity gates passed: **{g['passed']}**.", "", "```", json.dumps(g, indent=1), "```", "",
         "## Confirmatory (per-unit slope on measured IIA, question-level, Holm over the two)", "", S.HYP_HEADER]
    L += [S.hyp_row(k, h) for k, h in H.items()]
    L += ["", "## Per subspace (descriptive)", "", "| series | p | subspace | dev IIA | mean energy share f | mean excess over own GM (n) | overlap with original |",
          "|---|---|---|---|---|---|---|"]
    L += [f"| {v['series']} | {v['p']} | {n} | {fm(v['iia'])} | {fm(v['f'])} | {fm(v['excess'])} ({v['n_excess']}) | {fm(v['overlap'])} |" for n, v in per.items()]
    L += ["", f"Manipulation check (Spearman of IIA on p): " + "; ".join(f"series {s} {fm(v)}" for s, v in manip.items()) + ".",
          f"Pooled fit over the 10 subspaces, mean excess = {fm(fit[1])} + {fm(fit[0])} × IIA (descriptive; the intercept is the "
          "excess a learned output-influential subspace attracts without the value).", "",
          "Endpoints (p = 0, 1) are C40's subspaces; their selected epochs differ (3, 4, 4, 4); new subspaces keep the last epoch.", ""]
    (OUT / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
