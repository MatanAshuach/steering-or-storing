"""Re-analyses of stored records (excluded Llama questions, success-budget curves).

  python analyze_stored_records.py
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "forward_utils"))
import latent_forward as C  # noqa: E402
from attack_engine import stats as S  # noqa: E402
from attack_engine.engine import EPS_GRID  # noqa: E402

OUT = C.RESULTS / "stored_record_checks"
ARMS = ["C21", "A2"]
ROUTES = ["free", "das", "jtop", "rand16", "perp"]


def jl(pattern):
    return [json.loads(l) for f in sorted(glob.glob(str(pattern))) for l in open(f)]


def llama_exclusions():
    """Llama C34-expansion: excluded vs included questions on stored quantities."""
    rows = jl(C.RESULTS / "matched_controls_main" / "L1_s*of*.jsonl")
    if not rows:
        return None
    c27 = {r["uid"]: r for r in jl(C.RESULTS / "llama_das_and_attacks" / "attacks" / "*_s*of*.jsonl")}
    inc, exc = [], []
    for r in rows:
        n_acc = sum(bool(g.get("accepted")) for g in r["gm"])
        keep = r["feasible"] and r["model_ok"] and n_acc >= 2
        u = r["units"]["E1"]
        src = c27.get(u["uid"], {})
        rec = {"qid": r["qid"], "model_err": r["model_err"], "n_accepted": n_acc,
               "f_das": u.get("f_das"), "eps": src.get("eps"), "f_P_c27": src.get("f_P")}
        (inc if keep else exc).append(rec)
    out = {"n_included": len(inc), "n_excluded": len(exc), "fields": {}}
    for f in ["model_err", "n_accepted", "f_das", "eps", "f_P_c27"]:
        a = [x[f] for x in inc if x[f] is not None]
        b = [x[f] for x in exc if x[f] is not None]
        if a and b:
            out["fields"][f] = {"included_median": float(np.median(a)), "excluded_median": float(np.median(b)),
                                "p_two_sided": float(mannwhitneyu(a, b, alternative="two-sided").pvalue),
                                "n": [len(a), len(b)]}
    return out


def success_curves():
    """Cumulative success vs budget for the restricted routes."""
    res = {}
    for arm in ARMS:
        rows = jl(C.RESULTS / "restricted_routes" / f"units_{arm}_k20_s*of*.jsonl")
        if not rows:
            continue
        curves = {}
        for k in ROUTES:
            eps = [r["route"][k]["eps"] for r in rows]
            curves[k] = {str(b): float(np.mean([e is not None and e <= b for e in eps])) for b in EPS_GRID}
        res[arm] = {"n": len(rows), "cumulative_success": curves}
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    a, b = llama_exclusions(), success_curves()
    C.atomic_json(OUT / "summary.json", {"a_llama_exclusions": a, "b_success_curves": b})
    f = lambda x: "—" if x is None else f"{x:.3g}"
    L = ["# C41 — Re-analyses of stored measurements (results)", "",
         "Registered. Stored records only; no verdicts."]
    if a:
        L += ["", f"## (a) Llama gain-matching exclusions ({a['n_excluded']} excluded / {a['n_included']} included)", "",
              "| quantity | included median | excluded median | p (two-sided) | n |", "|---|---|---|---|---|"]
        for k, v in a["fields"].items():
            L.append(f"| {k} | {f(v['included_median'])} | {f(v['excluded_median'])} | {S.fmt_p(v['p_two_sided'])} | {v['n']} |")
    L += ["", "## (b) Cumulative success vs budget (C32 routes)", ""]
    shown = [0.07, 0.14, 0.2, 0.28, 0.4, 0.8, 1.6]
    for arm, d in b.items():
        L += [f"### {arm} (n = {d['n']}) — fraction of units solved at budget ≤ b", "",
              "| route | " + " | ".join(str(x) for x in shown) + " |", "|---|" + "---|" * len(shown)]
        for k, cur in d["cumulative_success"].items():
            L.append(f"| {k} | " + " | ".join(f(cur[str(x)]) for x in shown) + " |")
        L.append("")
    (OUT / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
