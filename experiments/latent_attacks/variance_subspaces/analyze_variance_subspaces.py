"""Registered analysis of the principal-axis and value-change-axis subspaces.

  python analyze_variance_subspaces.py [OUT]      # writes results/variance_subspaces/{RESULTS.md,summary.json}
"""
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "forward_utils"))
import latent_forward as C  # noqa: E402
from attack_engine import stats as S  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else C.RESULTS / "variance_subspaces"
C34X = C.RESULTS / "matched_controls_main"
MODELS = {"gpt2": ("C21", "GPT-2 Coconut"), "codi": ("A2", "CODI-GPT-2"), "llama": ("L1", "Llama-1B Coconut")}
NAMES = ["pca_z", "pca_d"]


def jl(pattern):
    return [json.loads(l) for f in sorted(glob.glob(str(pattern))) for l in open(f)]


def code_excess(arm):
    out = {}
    for r in jl(C34X / f"{arm}_s*of*.jsonl"):
        acc = [g["k"] for g in r["gm"] if g.get("accepted")]
        if r["feasible"] and r["model_ok"] and len(acc) >= 2:
            u = r["units"]["E1"]
            out[r["qid"]] = u["f_das"] - float(np.mean([u["f_gm"][k] for k in acc]))
    return out


def cand_excess(r, k):
    c = (r.get("gm") or {}).get(k)
    if not c or not c["feasible"] or not c["model_ok"] or len(c["shares"]) < 2:
        return None
    return r["f"][k] - float(np.mean(c["shares"]))


def summ(v):
    v = [x for x in v if x is not None]
    return {"n": len(v), "mean": float(np.mean(v)) if v else None, "ci": list(S.boot_ci(v)) if len(v) > 1 else None}


def main():
    res = {}
    for key, (arm, label) in MODELS.items():
        rows = jl(OUT / key / "shares_s*of*.jsonl")
        if not rows:
            continue
        geo = json.load(open(OUT / key / "geometry.json"))
        cx = code_excess(arm)
        H, desc = {}, {"geometry": geo, "raw_share_all_units": {"code": summ([r["f_code"] for r in rows])}}
        for k in NAMES:
            desc["raw_share_all_units"][k] = summ([r["f"][k] for r in rows])
            by_q, sp, ce = defaultdict(list), {}, {}
            for r in rows:
                e = cand_excess(r, k)
                if e is not None and r["qid"] in cx:
                    by_q[r["qid"]].append(e)
                    sp[r["qid"]] = r["split"]
            d = {"test": [], "valid": []}
            for q, v in by_q.items():
                d[sp[q]].append(cx[q] - float(np.mean(v)))
                ce[q] = float(np.mean(v))
            H[f"C47-H1-{k[-1]} ({label}): excess(code) > excess({k})"] = S.paired_hypothesis(d["test"], d["valid"])
            n_meas = sum(1 for r in rows if "gm" in r)
            n_inc = sum(1 for r in rows if cand_excess(r, k) is not None)
            desc[k] = {"excess": summ(list(ce.values())), "code_excess_same_questions": summ([cx[q] for q in ce]),
                       "questions_measured": n_meas, "questions_included": n_inc}
        for kk, p in zip(H, S.holm([h["p"] for h in H.values()])):
            H[kk]["p_holm"] = p
        res[key] = {"label": label, "hypotheses": H, "descriptive": desc}
    C.atomic_json(OUT / "summary.json", res)
    f = lambda x: "—" if x is None else f"{x:.3g}"
    ci = lambda s: f"[{f(s['ci'][0])}, {f(s['ci'][1])}]" if s.get("ci") else ""
    L = ["# C47 — the DAS code against natural-variation (PCA) subspaces (results)", "",
         "Pre-registered. Models without measurements are pending.", ""]
    for key, v in res.items():
        g = v["descriptive"]["geometry"]
        L += [f"## {v['label']}", "",
              f"Variance explained by the top 16 directions: pca_z {f(g['pca_z']['explained_top16'])}, pca_d "
              f"{f(g['pca_d']['explained_top16'])}; by the code: {f(g['pca_z']['code_explained'])} of state variance, "
              f"{f(g['pca_d']['code_explained'])} of value-difference variance. Overlap with the code: pca_z "
              f"{f(g['pca_z']['overlap_with_code'])}, pca_d {f(g['pca_d']['overlap_with_code'])}.", "",
              S.HYP_HEADER] + [S.hyp_row(k, h) for k, h in v["hypotheses"].items()]
        L += ["", "| subspace | raw share, all units | excess over own matched controls (questions) | code excess, same questions |",
              "|---|---|---|---|"]
        rs = v["descriptive"]["raw_share_all_units"]
        L.append(f"| code | {f(rs['code']['mean'])} {ci(rs['code'])} | (C34X) | |")
        for k in NAMES:
            dk = v["descriptive"][k]
            L.append(f"| {k} | {f(rs[k]['mean'])} {ci(rs[k])} | {f(dk['excess']['mean'])} {ci(dk['excess'])} "
                     f"({dk['questions_included']}/{dk['questions_measured']}) | {f(dk['code_excess_same_questions']['mean'])} |")
        L.append("")
    (OUT / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
