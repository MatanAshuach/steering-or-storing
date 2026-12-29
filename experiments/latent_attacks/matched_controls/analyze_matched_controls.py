"""Analysis of the main matched-control run.

  python analyze_matched_controls.py [<results dir>]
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

ARMS = {"C21": "GPT-2 Coconut × GSM8K, t2", "A2": "CODI-GPT-2 × GSM8K, t5", "L1": "Llama-1B Coconut × GSM8K, t1"}
C32 = C.RESULTS / "restricted_routes"


def jl(pattern):
    return [json.loads(l) for f in sorted(glob.glob(str(pattern))) for l in open(f)]


def le(e):
    return float(np.log(e if e is not None else EPS_CENSOR))


def hyp(x, sp):
    x, sp = np.asarray(x, float), np.asarray(sp)
    return S.paired_hypothesis(x[sp == "test"], x[sp == "valid"])


def main(out):
    out = Path(out)
    H, desc = {}, {}
    for arm, label in ARMS.items():
        rows = jl(out / f"{arm}_s*of*.jsonl")
        if not rows:
            continue
        split = lambda r: r["qid"].split("-")[0]
        gms = [g for r in rows for g in r["gm"]]
        inc = [r for r in rows if r["feasible"] and r["model_ok"] and sum(bool(g.get("accepted")) for g in r["gm"]) >= 2]
        q = {"questions": len(rows), "feasible": sum(r["feasible"] for r in rows), "model_ok": sum(r["model_ok"] for r in rows),
             "model_err_max": float(max(r["model_err"] for r in rows)), "gm_accepted": sum(bool(g.get("accepted")) for g in gms),
             "gm_total": len(gms), "gm_err_max_worst_accepted": float(max([g["err_max"] for g in gms if g.get("accepted")] or [np.nan])),
             "included": len(inc), "zero_ok": float(np.mean([r["zero_ok"] for r in rows])),
             "E2_reproduced": [sum(r["units"].get("E2", {}).get("reproduced", False) for r in rows), sum("E2" in r["units"] for r in rows)]}

        def exc(r, kind):
            u = r["units"].get(kind)
            if not u or not u.get("reproduced"):
                return None
            f = [fg for fg, g in zip(u["f_gm"], r["gm"]) if g.get("accepted") and fg is not None]
            return u["f_das"] - float(np.mean(f)), u["f_das"], float(np.mean(f))

        e1 = [(r, exc(r, "E1")) for r in inc if exc(r, "E1")]
        H[f"C34X-H1 {arm} ({label}): excess concentration e(E1) > 0"] = hyp([x[0] for _, x in e1], [split(r) for r, _ in e1])
        c32 = {r["uid"]: r for r in jl(C32 / f"units_{arm}_k20_s*of*.jsonl")} if arm != "L1" else {}

        def das_route(r):
            if arm == "L1":
                return r["routes"].get("das")
            c = c32.get(r["units"]["E1"]["uid"])
            return c["route"]["das"] if c else None

        rt = [r for r in inc if "routes" in r and das_route(r) is not None]
        H[f"C34X-H2 {arm} ({label}): log eps*(gm16) > log eps*(das)"] = hyp(
            [le(r["routes"]["gm16"]["eps"]) - le(das_route(r)["eps"]) for r in rt], [split(r) for r in rt])
        both = [r for r in rt if r.get("n_cont", 0) > 0 and das_route(r).get("transfer") is not None and r["routes"]["gm16"].get("transfer") is not None]
        H[f"C34X-H3 {arm} ({label}): transfer(das) > transfer(gm16)"] = hyp(
            [das_route(r)["transfer"] - r["routes"]["gm16"]["transfer"] for r in both], [split(r) for r in both])
        e2 = [(exc(r, "E1"), exc(r, "E2")) for r in inc if exc(r, "E1") and exc(r, "E2")]
        desc[arm] = {"label": label, "match_quality": q,
                     "f_das_E1": float(np.mean([x[1] for _, x in e1])) if e1 else None,
                     "f_gm_E1": float(np.mean([x[2] for _, x in e1])) if e1 else None,
                     "excess_E2": {"mean": float(np.mean([b[0] for _, b in e2])), "ci": S.boot_ci([b[0] for _, b in e2])} if e2 else None,
                     "E1_minus_E2": {"mean": float(np.mean([a[0] - b[0] for a, b in e2])), "ci": S.boot_ci([a[0] - b[0] for a, b in e2]), "n": len(e2)} if e2 else None,
                     "success_gm16": float(np.mean([r["routes"]["gm16"]["eps"] is not None for r in rt])) if rt else None,
                     "success_das": float(np.mean([das_route(r)["eps"] is not None for r in rt])) if rt else None,
                     "mean_transfer_das_gm16_common": [float(np.mean([das_route(r)["transfer"] for r in both])),
                                                       float(np.mean([r["routes"]["gm16"]["transfer"] for r in both]))] if both else None}
    for h, ph in zip(H.values(), S.holm([h["p"] if h.get("p") is not None else 1.0 for h in H.values()])):
        h["p_holm"] = ph
    C.atomic_json(out / "summary.json", {"hypotheses": H, "descriptive": desc})
    f = lambda x: "—" if x is None else f"{x:.3g}"
    L = ["# C34 expansion — gain-matched control on new questions and models (results)", "", "Registered.", ""]
    for arm, d in desc.items():
        L += [f"Match quality {arm}: {json.dumps(d['match_quality'])}", ""]
    L += ["## Confirmatory hypotheses", "", S.HYP_HEADER] + [S.hyp_row(k, h) for k, h in H.items()]
    L += ["", "## Descriptive", ""] + [f"- **{arm}**: {json.dumps({k: v for k, v in d.items() if k != 'match_quality'})}" for arm, d in desc.items()]
    (out / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else C.RESULTS / "matched_controls_main")
