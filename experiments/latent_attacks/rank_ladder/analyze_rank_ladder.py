"""Analysis of the rank ladder.

  python analyze_rank_ladder.py [<results dir>]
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

RANKS = ["1", "4", "16", "64"]


def jl(pattern):
    return [json.loads(l) for f in sorted(glob.glob(str(pattern))) for l in open(f)]


def le(e):
    return float(np.log(e if e is not None else EPS_CENSOR))


def est(x):
    x = np.asarray([v for v in x if v is not None], float)
    return {"n": len(x), "mean": float(x.mean()), "ci": S.boot_ci(x)} if len(x) else {"n": 0}


def main(out):
    out = Path(out)
    rows = jl(out / "units_s*of*.jsonl")
    res = {"n": len(rows), "zero_ok": float(np.mean([r["zero_ok"] for r in rows])), "overlap": {}, "ranks": {}}
    for k in rows[0]["overlap"]:
        res["overlap"][k] = float(np.median([r["overlap"][k] for r in rows]))
    ok = lambda r, k: k in r["routes"] and r["routes"][k]["eps"] is not None
    tr = lambda r, k: r["routes"][k].get("transfer") if ok(r, k) else None
    for rk in RANKS:
        m = [r["ranks"][rk]["gm_match"] for r in rows]
        das, gm = f"das{rk}", f"gm{rk}"
        has_gm = [r for r in rows if gm in r["routes"]]
        d = {"gm_feasible": sum(x["feasible"] for x in m), "gm_model_ok": sum(x["model_ok"] for x in m),
             "gm_available": len(has_gm), "median_model_err": float(np.median([x["model_err"] for x in m])),
             "success_das": float(np.mean([ok(r, das) for r in rows])),
             "success_gm": float(np.mean([ok(r, gm) for r in has_gm])) if has_gm else None,
             "median_eps_das": float(np.median([r["routes"][das]["eps"] or EPS_CENSOR for r in rows])),
             "median_eps_gm": float(np.median([r["routes"][gm]["eps"] or EPS_CENSOR for r in has_gm])) if has_gm else None,
             "log_eps_gm_minus_das": est([le(r["routes"][gm]["eps"]) - le(r["routes"][das]["eps"]) for r in has_gm]),
             "transfer_das_among_successes": est([tr(r, das) for r in rows if r["n_cont"] > 0]),
             "transfer_gm_among_successes": est([tr(r, gm) for r in has_gm if r["n_cont"] > 0]),
             "functional_das_all": est([(tr(r, das) or 0.0) for r in rows if r["n_cont"] > 0]),
             "functional_gm_all": est([(tr(r, gm) or 0.0) for r in has_gm if r["n_cont"] > 0]),
             "transfer_das_minus_gm_common": est([tr(r, das) - tr(r, gm) for r in has_gm
                                                  if r["n_cont"] > 0 and tr(r, das) is not None and tr(r, gm) is not None]),
             "share_c1_attack_das": float(np.median([r["share_c1_attack"][das] for r in rows])),
             "share_c1_attack_gm": float(np.median([r["share_c1_attack"][gm] for r in has_gm])) if has_gm else None}
        res["ranks"][rk] = d
    res["rand64"] = {"success": float(np.mean([ok(r, "rand64") for r in rows])),
                     "median_eps": float(np.median([r["routes"]["rand64"]["eps"] or EPS_CENSOR for r in rows])),
                     "transfer_among_successes": est([tr(r, "rand64") for r in rows if r["n_cont"] > 0]),
                     "share_c1_attack": float(np.median([r["share_c1_attack"]["rand64"] for r in rows]))}
    C.atomic_json(out / "summary.json", res)
    f = lambda x: "—" if x is None else f"{x:.3g}"
    e = lambda h: f"{f(h.get('mean'))} [{f(h['ci'][0])}, {f(h['ci'][1])}] (n {h['n']})" if h.get("n") else "—"
    L = ["# C37 — Rank ladder of the value code (results)", "", "Registered. Estimates with 95% bootstrap CIs; no verdicts.", "",
         f"n = {res['n']} units; zero_ok {f(res['zero_ok'])}. Median code overlaps between ranks (‖Q_aᵀQ_b‖²/min rank): {json.dumps({k: round(v, 3) for k, v in res['overlap'].items()})}", "",
         "| rank | GM available (feasible / model-ok) | success das / gm | median ε\\* das / gm | log ε\\* gm − das | transfer das (succ.) | transfer gm (succ.) | functional das / gm (all) | transfer das − gm (common) | C1-attack share das / gm |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for rk, d in res["ranks"].items():
        L.append(f"| {rk} | {d['gm_available']} ({d['gm_feasible']} / {d['gm_model_ok']}) | {f(d['success_das'])} / {f(d['success_gm'])} | "
                 f"{f(d['median_eps_das'])} / {f(d['median_eps_gm'])} | {e(d['log_eps_gm_minus_das'])} | {e(d['transfer_das_among_successes'])} | "
                 f"{e(d['transfer_gm_among_successes'])} | {f(d['functional_das_all'].get('mean'))} / {f(d['functional_gm_all'].get('mean'))} | "
                 f"{e(d['transfer_das_minus_gm_common'])} | {f(d['share_c1_attack_das'])} / {f(d['share_c1_attack_gm'])} |")
    r64 = res["rand64"]
    L += ["", f"rand64: success {f(r64['success'])}, median ε\\* {f(r64['median_eps'])}, transfer {e(r64['transfer_among_successes'])}, "
          f"C1-attack share {f(r64['share_c1_attack'])}."]
    (out / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else C.RESULTS / "rank_ladder")
