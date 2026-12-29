"""Registered analysis of controls matched in number-logit gain.

  python analyze_logit_lens_controls.py [<results dir>]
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

ARMS = {"C21": "GPT-2 Coconut, t2", "A2": "CODI-GPT-2, t5", "L1": "Llama-3.2-1B Coconut, t1"}
G0_TOL, G1_TOL, G3_SHARE, G3_ORTH, G3_CODE = 1e-3, 1e-2, 1e-6, 1e-5, 1e-6


def jl(pattern):
    return [json.loads(l) for f in sorted(glob.glob(str(pattern))) for l in open(f)]


def acc(con):
    return [c for c in con["cands"] if c.get("accepted")]


def included(con):
    return con["feasible"] and con["model_ok"] and len(acc(con)) >= 2


def hyp(pairs):
    """pairs: list of (split, value) -> S.paired_hypothesis on test / valid."""
    t = [v for s, v in pairs if s == "test"]
    v = [v for s, v in pairs if s == "valid"]
    return S.paired_hypothesis(t, v)


def two_sided(pairs):
    t = [v for s, v in pairs if s == "test"]
    v = [v for s, v in pairs if s == "valid"]
    return S.paired_hypothesis(t, v, two_sided=True)


def ci(x):
    x = [v for v in x if v is not None]
    return {"mean": float(np.mean(x)), "ci": S.boot_ci(x), "n": len(x)} if x else None


def main(out):
    out = Path(out)
    H, D, G = {}, {}, {}
    for arm, label in ARMS.items():
        rows = jl(out / f"{arm}_s*of*.jsonl")
        if not rows:
            continue
        g = {"questions": len(rows),
             "G0_tap_max": max(r["gates"]["g0_tap_rel"] for r in rows),
             "G0_min_positions": min(r["gates"]["n_pos"] for r in rows),
             "argmax_ok_rate": float(np.mean([r["gates"]["argmax_ok"] for r in rows])),
             "n_number_ids": rows[0]["gates"]["n_number_ids"],
             "G1_fail": [r["qid"] for r in rows if r["gates"]["adjoint_err"] > G1_TOL],
             "G1_max": max(r["gates"]["adjoint_err"] for r in rows),
             "G3_share_max": max(r["gates"]["f_das_err"] for r in rows)}
        newc = [c for r in rows for c in acc(r["B"])]
        g["G3_orth_max"] = max([c["orth_err"] for c in newc] or [0.0])
        g["G3_code_max"] = max([c["code_err"] for c in newc] or [0.0])
        g["G0_pass"] = g["G0_tap_max"] <= G0_TOL and g["G0_min_positions"] >= 2
        g["G3_pass"] = g["G3_share_max"] <= G3_SHARE and g["G3_orth_max"] <= G3_ORTH and g["G3_code_max"] <= G3_CODE
        # G2 (descriptive): rebuilt C34X candidates against the stored records
        rebuilt = [c for r in rows if "A" in r for c in r["A"]["cands"] if c.get("built")]
        g["G2_acceptance_agree"] = float(np.mean([bool(c["accepted"]) == c["stored_accepted"] for c in rebuilt])) if rebuilt else None
        dif = [abs(c["f"] - c["f_stored"]) for c in rebuilt if c.get("accepted") and c.get("f_stored") is not None]
        g["G2_share_maxdiff"] = max(dif) if dif else None
        G[arm] = g
        if not (g["G0_pass"] and g["G3_pass"]):
            D[arm] = {"label": label, "blocked": True}
            continue
        ok = [r for r in rows if r["qid"] not in set(g["G1_fail"])]

        # Stage A: hidden-state-matched controls (rebuilt), read through the number-logit lens
        A = [r for r in ok if "A" in r and len(acc(r["A"])) >= 2]
        sA, sA_all, exc_h, gsh = [], [], [], []
        for r in A:
            cs = acc(r["A"])
            sA.append((r["split"], float(np.log(sum(r["lam_num_das"]) / np.mean([sum(c["lam_num"]) for c in cs])))))
            sA_all.append((r["split"], float(np.log(sum(r["lam_all_das"]) / np.mean([sum(c["lam_all"]) for c in cs])))))
            exc_h.append((r["split"], r["f_das"] - float(np.mean([c["f"] for c in cs]))))
            if r["g_share_das"] is not None:
                gsh.append((r["split"], r["g_share_das"] - float(np.mean([c["g_share"] for c in cs]))))
        H[f"C55-HA {arm} ({label}): log number-logit gain, DAS over hidden-matched controls > 0"] = hyp(sA)

        # Stage B: controls matched in number-logit gain
        Bq = [r for r in ok if included(r["B"])]
        exc_n, f_ctrl, hid_ratio = [], [], []
        for r in Bq:
            cs = acc(r["B"])
            fc = float(np.mean([c["f"] for c in cs]))
            exc_n.append((r["split"], r["f_das"] - fc))
            f_ctrl.append(fc)
            if "A" in r:
                hid_ratio.append(float(np.log(np.mean([sum(c["lam_hidden"]) for c in cs]) / sum(r["A"]["lam_das"]))))
        H[f"C55-HB {arm} ({label}): excess over number-logit-matched controls > 0"] = hyp(exc_n)

        exh = {r["qid"]: r["f_das"] - float(np.mean([c["f"] for c in acc(r["A"])])) for r in A}
        both = [(r["split"], (r["f_das"] - float(np.mean([c["f"] for c in acc(r["B"])]))) - exh[r["qid"]]) for r in Bq if r["qid"] in exh]
        f_das_B = [r["f_das"] for r in Bq]
        D[arm] = {
            "label": label,
            "stageA": {"n": len(A), "excluded_rebuild_lt2": sum(1 for r in ok if "A" in r and len(acc(r["A"])) < 2),
                       "gain_ratio_num_geomean": float(np.exp(np.mean([v for _, v in sA]))) if sA else None,
                       "log_gain_ratio_all": ci([v for _, v in sA_all]),
                       "excess_hidden_rebuilt": ci([v for _, v in exc_h]),
                       "target_margin_share_das_minus_ctrl": ci([v for _, v in gsh])},
            "stageB": {"questions": len(ok), "feasible": sum(r["B"]["feasible"] for r in ok),
                       "model_ok": sum(r["B"]["model_ok"] for r in ok),
                       "accepted_draws": sum(len(acc(r["B"])) for r in ok), "draws": sum(len(r["B"]["cands"]) for r in ok),
                       "included": len(Bq), "mean_f_das": float(np.mean(f_das_B)) if Bq else None,
                       "mean_f_num_ctrl": float(np.mean(f_ctrl)) if Bq else None,
                       "ratio_of_means": float(np.mean(f_das_B) / np.mean(f_ctrl)) if Bq else None,
                       "hidden_gain_ratio_of_num_ctrl_geomean": float(np.exp(np.mean(hid_ratio))) if hid_ratio else None},
            "excess_num_minus_hidden": two_sided(both) if both else None,
        }
    for h, ph in zip(H.values(), S.holm([h["p"] if h.get("p") is not None else 1.0 for h in H.values()])):
        h["p_holm"] = ph
        if h.get("p") is not None:
            h["verdict"] = S.verdict(ph, h["mean_test"], h["mean_valid"], h.get("p_reversed"))
    C.atomic_json(out / "summary.json", {"gates": G, "hypotheses": H, "descriptive": D})
    L = ["# C55 — matched controls read through the logit lens (results)", "", "Registered.", "",
         "## Gates", ""] + [f"- **{a}**: {json.dumps(g)}" for a, g in G.items()]
    L += ["", "## Confirmatory hypotheses (Holm over the six)", "", S.HYP_HEADER] + [S.hyp_row(k, h) for k, h in H.items()]
    L += ["", "## Descriptive", ""] + [f"- **{a}**: {json.dumps(d)}" for a, d in D.items()]
    (out / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else C.RESULTS / "logit_lens_controls")
