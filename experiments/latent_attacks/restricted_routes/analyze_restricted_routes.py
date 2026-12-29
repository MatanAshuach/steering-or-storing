"""Registered analysis of the restricted-route searches.

  python analyze_restricted_routes.py [<results dir>]   # reads units_*_k20_*.jsonl (main) and units_*_k60_*.jsonl (R1); writes summary.json, RESULTS.md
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

ARMS = {"C21": "GPT-2 Coconut × GSM8K, t2", "A2": "CODI-GPT-2 × GSM8K, t5"}
ROUTES = ["free", "das", "rand16", "jtop", "perp"]


def load(out, arm, k):
    return [json.loads(l) for f in sorted(glob.glob(str(out / f"units_{arm}_k{k}_s*of*.jsonl"))) for l in open(f)]


def le(r, route):
    return S.log_eps(r["route"][route]["eps"], EPS_CENSOR)


def eps_hyp(rows, a, b):
    """log eps*(a) - log eps*(b) > 0."""
    d = lambda s: [le(r, a) - le(r, b) for r in rows if r["split"] == s]
    return S.paired_hypothesis(d("test"), d("valid"))


def tr(r, route):
    return r["route"][route].get("transfer")


def transfer_hyp(rows, a, b):
    keep = [r for r in rows if tr(r, a) is not None and tr(r, b) is not None]
    d = lambda s: [tr(r, a) - tr(r, b) for r in keep if r["split"] == s]
    h = S.paired_hypothesis(d("test"), d("valid"))
    h.update(rate_a=float(np.mean([tr(r, a) for r in keep])) if keep else None,
             rate_b=float(np.mean([tr(r, b) for r in keep])) if keep else None)
    return h


def med(x):
    x = [v for v in x if v is not None]
    return float(np.median(x)) if x else None


def mean(x):
    x = [v for v in x if v is not None]
    return float(np.mean(x)) if x else None


def main(out):
    out = Path(out)
    H, desc, gates = {}, {}, {}
    for arm, label in ARMS.items():
        rows = load(out, arm, 20)
        if not rows:
            continue
        ok = lambda r, k: r["route"][k]["eps"] is not None
        gates[arm] = {"G1_zero_ok": float(np.mean([r["zero_ok"] for r in rows])),
                      "G2_basis_err_max": float(max(v for r in rows for v in r["basis_err"].values())),
                      "G3_free_success": float(np.mean([ok(r, "free") for r in rows])),
                      "G4_family_target_ok": float(np.mean([r["family_target_ok"] for r in rows if r["family"]] or [1.0]))}
        H[f"C32-H1 {arm} ({label}): log eps*(das) > log eps*(free)"] = eps_hyp(rows, "das", "free")
        H[f"C32-H2 {arm} ({label}): log eps*(rand16) > log eps*(das)"] = eps_hyp(rows, "rand16", "das")
        H[f"C32-H3 {arm} ({label}): log eps*(das) > log eps*(jtop)"] = eps_hyp(rows, "das", "jtop")
        H[f"C32-H4 {arm} ({label}): transfer(das) > transfer(free)"] = transfer_hyp(rows, "das", "free")
        H[f"C32-H5 {arm} ({label}): transfer(das) > transfer(jtop)"] = transfer_hyp(rows, "das", "jtop")
        per = {}
        for k in ROUTES:
            succ = [r for r in rows if ok(r, k)]
            eps = np.array([r["route"][k]["eps"] or EPS_CENSOR for r in rows])
            per[k] = {"success": len(succ) / len(rows), "median_eps_censored": float(np.median(eps)),
                      "median_eps_ci": S.boot_ci(eps, np.median),
                      "median_f_P": med([r["route"][k]["f_P"] for r in succ]),
                      "median_rho_code": med([r["route"][k]["rho_code"] for r in succ]),
                      "median_rho_traj": med([r["route"][k]["rho_traj"] for r in succ]),
                      "mean_transfer": mean([r["route"][k]["transfer"] for r in succ]),
                      "n_transfer": sum(r["route"][k].get("transfer") is not None for r in succ)}
        mc = {}
        for a_, b_ in [("das", "rand16"), ("jtop", "das"), ("free", "perp")]:
            n10, n01, p = S.mcnemar([ok(r, a_) for r in rows], [ok(r, b_) for r in rows], "greater")
            mc[f"success {a_} > {b_}"] = {"discordant": [n10, n01], "p": p}
        r1 = {}
        R1 = {r["uid"]: r for r in load(out, arm, 60)}
        main_ = {r["uid"]: r for r in rows}
        for k in ["das", "rand16"]:
            pair = [(le(main_[u], k), le(r, k)) for u, r in R1.items() if u in main_]
            if pair:
                d = np.array([b - a for a, b in pair])
                r1[k] = {"n": len(d), "median_log_change_k60_minus_k20": float(np.median(d)),
                         "share_lower_with_k60": float((d < 0).mean()),
                         "median_eps_k60": float(np.exp(np.median([b for _, b in pair]))),
                         "median_eps_free_same_units": float(np.exp(np.median([le(main_[u], "free") for u in R1 if u in main_])))}
        desc[arm] = {"label": label, "n": len(rows), "n_family": sum(r["family"] for r in rows),
                     "n_with_continuations": sum(r["n_cont"] > 0 for r in rows), "routes": per, "mcnemar_exploratory": mc,
                     "perp_minus_free_log_eps": {**dict(zip(["median", "mean", "p_two_sided"],
                                                            S.wilcoxon([le(r, "perp") - le(r, "free") for r in rows], "two-sided")))},
                     "median_jtop_code_overlap": med([r["jtop_code_overlap"] for r in rows]),
                     "mean_transfer_c1_natural": mean([r.get("transfer_c1") for r in rows]),
                     "mean_transfer_random_free_norm": mean([r.get("transfer_rand") for r in rows]), "R1": r1}
    for h, ph in zip(H.values(), S.holm([h["p"] if h["p"] is not None else 1.0 for h in H.values()])):
        h["p_holm"] = ph
    gates_ok = {arm: {"G1": v["G1_zero_ok"] == 1.0, "G2": v["G2_basis_err_max"] < 1e-5, "G3": v["G3_free_success"] >= 0.95,
                      "G4": v["G4_family_target_ok"] == 1.0} for arm, v in gates.items()}
    C.atomic_json(out / "summary.json", {"gates": gates, "gates_passed": gates_ok, "hypotheses": H, "descriptive": desc})
    f = lambda x: "—" if x is None else f"{x:.3g}"
    L = ["# C32 — Price of the semantic route (results)", "", "Pre-registered.", "",
         f"Gates: {gates}", "", f"Gates passed: {gates_ok}", "", "## Confirmatory hypotheses", "",
         "ε hypotheses: mean difference in log ε* (censored at 2.26). Transfer hypotheses: mean difference in per-unit "
         "transfer rate (rates a / b in parentheses).", "", S.HYP_HEADER]
    for k, h in H.items():
        extra = f" ({h['rate_a']:.2f} vs {h['rate_b']:.2f})" if h.get("rate_a") is not None else ""
        L.append(S.hyp_row(k + extra, h))
    for arm, d in desc.items():
        L += ["", f"## {arm}: {d['label']} (n = {d['n']}; with question variants {d['n_family']}; with ≥ 1 valid continuation "
              f"{d['n_with_continuations']})", "",
              "| route | success | median ε* (censored) [95% CI] | median f_P | median ρ_code | median ρ_traj | mean transfer (n) |",
              "|---|---|---|---|---|---|---|"]
        for k, p in d["routes"].items():
            ci = p["median_eps_ci"]
            L.append(f"| {k} | {f(p['success'])} | {f(p['median_eps_censored'])} [{f(ci[0])}, {f(ci[1])}] | {f(p['median_f_P'])} | "
                     f"{f(p['median_rho_code'])} | {f(p['median_rho_traj'])} | {f(p['mean_transfer'])} ({p['n_transfer']}) |")
        L += ["", f"- Reference transfer: natural code c1 at natural magnitude {f(d['mean_transfer_c1_natural'])}; random vector at "
              f"the free δ's norm {f(d['mean_transfer_random_free_norm'])}. Median overlap of V16 with the code "
              f"{f(d['median_jtop_code_overlap'])} (random 0.0208).",
              f"- Exploratory perp − free (log ε*): {d['perp_minus_free_log_eps']}",
              f"- Exploratory success McNemar: {d['mcnemar_exploratory']}", f"- R1 (60 steps per budget): {d['R1']}"]
    L += ["", "Everything except H1–H5 per arm is exploratory."]
    (out / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else C.RESULTS / "restricted_routes")
