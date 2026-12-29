"""Registered analysis of the Llama-3.2-1B Coconut DAS subspace and attacks.

  python analyze_llama_das_and_attacks.py [<results dir>]
"""
import glob
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "forward_utils"))
import latent_forward as C  # noqa: E402
from attack_engine import stats as S  # noqa: E402

_spec = importlib.util.spec_from_file_location("c21_analyze", HERE.parent / "attack_energy_in_das/analyze_attack_energy_in_das.py")
_c21 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_c21)
mcnemar_hyp, clean_nan = _c21.mcnemar_hyp, _c21.clean_nan  # C21's helpers, unchanged


def main(out):
    out = Path(out)
    das = json.load(open(out / "das_llama.json"))
    infos = [json.load(open(f)) for f in sorted(glob.glob(str(out / "units" / "info_*.json")))]
    rows = [r for f in sorted(glob.glob(str(out / "attacks" / "*.jsonl"))) for r in map(json.loads, open(f))]
    ok = [r for r in rows if r["eps"] is not None]
    E1 = [r for r in ok if r["target"]["full"]]
    ctl = [json.loads(l) for l in open(out / "controls.jsonl")] if (out / "controls.jsonl").exists() else []
    checks = [v for r in ctl for v in r["checks"].values()]
    gates = {"G0_native_agreement": min(i["native_agreement_first60"] for i in infos if i["native_agreement_first60"] is not None),
             "G1_zero_is_clean": float(np.mean([r["preds"]["zero"] == r["ans_old"] for r in ok])) if ok else None,
             "G2_orthonormal": das["orth_err"] < 1e-4 and max(r["rand_orth_err"] for r in ok) < 1e-4,
             "G3_construction_max_err": max(checks) if checks else None,
             "G4_subspace_valid": das["dev_iia"] > das["random_dev_iia"]}
    testable = gates["G4_subspace_valid"]
    sp = lambda L: np.array([r["split"] for r in L])
    H = {}
    d = np.array([r["f_P"] - r["f_Pr"] for r in E1])
    s1 = sp(E1)
    H["C27-H1: attack energy share in the value code > random 16-dim"] = S.paired_hypothesis(d[s1 == "test"], d[s1 == "valid"])
    H["C27-H2: removing random 16-dim keeps the attack more than removing the code"] = mcnemar_hyp(
        [r["target"]["notPr"] for r in E1], [r["target"]["notP"] for r in E1], s1)
    feas = [r for r in ctl if r["feasible"]]
    H["C27-H3: energy-matched removal keeps the attack more than code removal (both at full norm)"] = mcnemar_hyp(
        [r["target"]["em_rand_rescaled"] for r in feas], [r["target"]["notP_rescaled"] for r in feas], sp(feas))
    sw = [r for r in ctl if r.get("v2_hit")]
    H["C27-H4: swap_V2 yields V2's answer more than swap_rand"] = mcnemar_hyp(
        [r["v2_hit"]["swap_V2"] for r in sw], [r["v2_hit"]["swap_rand"] for r in sw], sp(sw))
    for h, ph in zip(H.values(), S.holm([h["p"] for h in H.values()])):
        h["p_holm"] = ph
        if not testable:
            h["verdict"] = "NOT TESTABLE (no valid subspace, G4)"
    rate = lambda L, k, fld="target": float(np.mean([r[fld][k] for r in L])) if L else None
    desc = {"das": {k: das[k] for k in ["t_star", "selection", "dev_iia", "random_dev_iia", "n_train", "n_dev", "hidden"]},
            "units": infos, "attacked": len(rows), "attack_success": len(ok) / max(len(rows), 1), "causal_E1": len(E1),
            "median_eps": float(np.median([r["eps"] for r in ok])) if ok else None,
            "median_f_P": float(np.median([r["f_P"] for r in E1])) if E1 else None,
            "median_f_Pr": float(np.median([r["f_Pr"] for r in E1])) if E1 else None,
            "target_rates": {k: rate(E1, k) for k in ["full", "P", "notP", "Pr", "notPr"]},
            "controls_feasible": {k: rate(feas, k) for k in ["notP_rescaled", "em_rand", "em_pca", "em_rand_rescaled", "em_pca_rescaled"]},
            "swap_n": len(sw), "swap_V2_hit": {k: rate(sw, k, "v2_hit") for k in ["swap_V2", "swap_V1", "swap_rand", "codeV2_only", "das_V2"]},
            "swap_V2_gives_V1": float(np.mean([r["v1_hit_swap"] for r in sw])) if sw else None}
    C.atomic_json(out / "summary.json", clean_nan({"gates": gates, "hypotheses": H, "descriptive": desc}))
    L = ["# C27 — Value-code analysis on Llama-1B Coconut (results)", "", "Pre-registered.", "",
         f"Gates: {gates}", "", f"DAS: {desc['das']}", "", "## Confirmatory hypotheses", "", S.HYP_HEADER]
    L += [S.hyp_row(k, h) for k, h in H.items()]
    L += ["", "## Descriptive", "", "```", json.dumps({k: v for k, v in desc.items() if k != "das"}, indent=1), "```",
          "", "Everything except H1–H4 is exploratory."]
    (out / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else C.RESULTS / "llama_das_and_attacks")
