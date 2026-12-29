"""Analysis of the matched-control pilot (questions on which the matching rules were fixed).

  python analyze_matched_controls_pilot.py [<results dir>]   # writes summary.json, RESULTS.md
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "forward_utils"))
import latent_forward as C  # noqa: E402
from attack_engine import stats as S  # noqa: E402
from attack_engine.engine import EPS_CENSOR  # noqa: E402

ALPHAS, SOURCES = ["0.25", "0.5", "1.0", "1.5"], ["delta", "c1", "nat", "nat_perp"]


def jl(pattern):
    return [json.loads(l) for f in sorted(glob.glob(pattern)) for l in open(f)]


def est(x):
    """Question-level estimate: mean, bootstrap 95% CI, two-sided Wilcoxon p (descriptive)."""
    x = np.asarray([v for v in x if v is not None], float)
    if len(x) == 0:
        return {"n": 0}
    _, _, p = S.wilcoxon(x, "two-sided")
    return {"n": len(x), "mean": float(x.mean()), "median": float(np.median(x)), "ci": S.boot_ci(x), "p_two_sided": p}


def ratio_est(num, den, seed=0):
    """Ratio of means with a bootstrap CI over units (one unit per question in Part B)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(2000):
        i = rng.integers(0, len(num), len(num))
        bs.append(num[i].sum() / den[i].sum())
    return {"n": len(num), "ratio": float(num.sum() / den.sum()), "ci": (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))),
            "median_unit_ratio": float(np.median(num / den))}


def part_a(out):
    rows = jl(str(out / "gm_s*of*.jsonl"))
    if not rows:
        return None, None
    gms = [g for r in rows for g in r["gm"]]
    acc = [g for g in gms if g.get("accepted")]
    quality = {"questions": len(rows), "feasible": sum(r["feasible"] for r in rows), "model_ok": sum(r["model_ok"] for r in rows),
               "model_err_median": float(np.median([r["model_err"] for r in rows])), "model_err_max": float(max(r["model_err"] for r in rows)),
               "gm_built": sum(bool(g.get("built")) for g in gms), "gm_total": len(gms), "gm_accepted": len(acc),
               "gm_err_max_median": float(np.median([g["err_max"] for g in gms if g.get("built")])) if any(g.get("built") for g in gms) else None,
               "gm_err_max_worst_accepted": float(max(g["err_max"] for g in acc)) if acc else None,
               "gm_err_trace_worst_accepted": float(max(g["err_trace"] for g in acc)) if acc else None,
               "orth_err_max": float(max(g["orth_err"] for g in gms if g.get("built"))) if acc else None,
               "code_err_max": float(max(g["code_err"] for g in gms if g.get("built"))) if acc else None,
               "adjoint_err_max": float(max(r["adjoint_err"] for r in rows)), "zero_ok": float(np.mean([r["zero_ok"] for r in rows])),
               "target_ok": float(np.mean([u["target_ok"] for r in rows for u in r["units"].values()])),
               "tau2_median": float(np.median([r["tau2"] for r in rows]))}
    inc = [r for r in rows if r["feasible"] and r["model_ok"] and sum(bool(g.get("accepted")) for g in r["gm"]) >= 2]
    quality["included_questions"] = len(inc)
    quality["excluded"] = {r["qid"]: ("infeasible" if not r["feasible"] else "model_inaccurate" if not r["model_ok"] else "<2 accepted GM")
                           for r in rows if r not in inc}

    def e(r, kind):
        u = r["units"][kind]
        f = [fg for fg, g in zip(u["f_gm"], r["gm"]) if g.get("accepted") and fg is not None]
        return u["f_das"] - float(np.mean(f)), u["f_das"], float(np.mean(f)), u["f_rand16"], u["f_v16"]

    E = {kind: [e(r, kind) for r in inc] for kind in ["E1", "E2"]}
    res = {kind: {"excess": est([x[0] for x in v]), "f_das": est([x[1] for x in v]), "f_gm": est([x[2] for x in v]),
                  "f_rand16": est([x[3] for x in v]), "f_v16": est([x[4] for x in v]),
                  "median_das_over_gm": float(np.median([x[1] / x[2] for x in v])) if v else None} for kind, v in E.items()}
    res["E1_minus_E2_excess"] = est([a[0] - b[0] for a, b in zip(E["E1"], E["E2"])])
    route = jl(str(out / "route_s*of*.jsonl"))
    c32 = {r["uid"]: r for r in jl(str(C.RESULTS / "restricted_routes" / "units_C21_k20_s*of*.jsonl"))}
    le = lambda e_: float(np.log(e_ if e_ is not None else EPS_CENSOR))
    causal = {"n_route": len(route), "n_with_c32": sum(r["uid"] in c32 for r in route),
              "gm16_success": float(np.mean([r["eps"] is not None for r in route])) if route else None}
    paired = [(r, c32[r["uid"]]) for r in route if r["uid"] in c32]
    for k in ["das", "free", "rand16", "jtop"]:
        causal[f"log_eps_gm16_minus_{k}"] = est([le(r["eps"]) - le(c["route"][k]["eps"]) for r, c in paired])
        causal[f"success_{k}"] = float(np.mean([c["route"][k]["eps"] is not None for _, c in paired])) if paired else None
    tr = [(c["route"]["das"].get("transfer"), r.get("transfer")) for r, c in paired]
    causal["transfer_das_minus_gm16"] = est([a - b for a, b in tr if a is not None and b is not None])
    causal["mean_transfer_gm16"] = est([b for _, b in tr if b is not None])
    res["causal"] = causal
    return quality, res


def part_b(out):
    res = {}
    for arm in ["C21", "A2"]:
        rows = jl(str(out / f"paths_{arm}_s*of*.jsonl"))
        if not rows:
            continue
        a = {"n": len(rows), "zero_ok": float(np.mean([r["zero_ok"] for r in rows])),
             "delta_full_ok": float(np.mean([r["greedy"]["delta"]["full"]["target"] for r in rows])), "sources": {}}
        for s in SOURCES:
            d = {"greedy_target_alpha1": {mo: float(np.mean([r["greedy"][s][mo]["target"] for r in rows])) for mo in ["full", "direct", "prop"]},
                 "alpha": {}}
            for al in ALPHAS:
                m = lambda r, mo: r["m"][s][al][mo] - r["m_clean"]
                full = [m(r, "full") for r in rows]
                I = [m(r, "full") - m(r, "direct") - m(r, "prop") for r in rows]
                add = [m(r, "direct") + m(r, "prop") for r in rows]
                d["alpha"][al] = {"mean_total": float(np.mean(full)), "mean_direct": float(np.mean([m(r, "direct") for r in rows])),
                                  "mean_prop": float(np.mean([m(r, "prop") for r in rows])), "mean_I": float(np.mean(I)),
                                  "I_over_total": ratio_est(I, full), "additive_over_total": ratio_est(add, full)}
            a["sources"][s] = d
        res[arm] = a
    return res


def main(out):
    out = Path(out)
    qa, ra = part_a(out)
    rb = part_b(out)
    C.atomic_json(out / "summary.json", {"partA_match_quality": qa, "partA_estimates": ra, "partB": rb})
    f = lambda x: "—" if x is None else f"{x:.3g}"
    ci = lambda h: f"[{f(h['ci'][0])}, {f(h['ci'][1])}]" if h.get("ci") else ""
    L = ["# C34 pilot — gain-matched control and path interaction (results)", "",
         "Pre-registered. **Pilot: estimates with 95% bootstrap CIs over questions; no verdicts.**", ""]
    if qa:
        L += ["## Part A — match quality (acceptance rules applied mechanically)", "", "```", json.dumps(qa, indent=1), "```", "",
              "## Part A — concentration in the code vs gain-matched (GM) subspaces (included questions only)", "",
              "| kind | f(DAS) | mean f(GM) | f(rand16) | f(V16) | excess e = f(DAS) − f(GM) [CI] | p | median f(DAS)/f(GM) |",
              "|---|---|---|---|---|---|---|---|"]
        for kind in ["E1", "E2"]:
            r = ra[kind]
            L.append(f"| {kind} | {f(r['f_das'].get('mean'))} | {f(r['f_gm'].get('mean'))} | {f(r['f_rand16'].get('mean'))} | "
                     f"{f(r['f_v16'].get('mean'))} | {f(r['excess'].get('mean'))} {ci(r['excess'])} | {S.fmt_p(r['excess'].get('p_two_sided'))} | "
                     f"{f(r['median_das_over_gm'])} |")
        h = ra["E1_minus_E2_excess"]
        L += ["", f"E1 − E2 excess (paired within question; supporting/weakening evidence only): {f(h.get('mean'))} {ci(h)}, "
              f"p {S.fmt_p(h.get('p_two_sided'))}, n {h.get('n')}", "", "### Causal gm16 route vs C32 routes (same E1 units)", "",
              "```", json.dumps(ra["causal"], indent=1), "```", ""]
    if rb:
        L += ["## Part B — path interaction (I = m_full − m_direct − m_prop + m_clean; ratios of means, CI over units)", ""]
        for arm, a in rb.items():
            L += [f"### {arm} (n = {a['n']}; zero_ok {f(a['zero_ok'])}; δ full reproduces target {f(a['delta_full_ok'])})", "",
                  "| source | α | total Δm | direct Δm | prop Δm | I / total [CI] | additive / total [CI] |", "|---|---|---|---|---|---|---|"]
            for s, d in a["sources"].items():
                for al, x in d["alpha"].items():
                    L.append(f"| {s} | {al} | {f(x['mean_total'])} | {f(x['mean_direct'])} | {f(x['mean_prop'])} | "
                             f"{f(x['I_over_total']['ratio'])} {ci(x['I_over_total'])} | {f(x['additive_over_total']['ratio'])} {ci(x['additive_over_total'])} |")
            L += ["", "Greedy target rate at α = 1 (full / direct / prop): " + "; ".join(
                f"{s} {f(d['greedy_target_alpha1']['full'])} / {f(d['greedy_target_alpha1']['direct'])} / {f(d['greedy_target_alpha1']['prop'])}"
                for s, d in a["sources"].items()), ""]
    (out / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else C.RESULTS / "matched_controls_pilot")
