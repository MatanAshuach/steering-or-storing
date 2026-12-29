"""Registered analysis of the CODI-GPT-2 DAS subspace and attacks.

  python analyze_codi_das_and_attacks.py [<results dir>]
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "forward_utils"), str(HERE.parent / "attack_energy_in_das")]
import latent_forward as C  # noqa: E402
from attack_engine import stats as S  # noqa: E402
from analyze_attack_energy_in_das import clean_nan, mcnemar_hyp  # noqa: E402


def main(out):
    out = Path(out)
    H, desc, validity = {}, {}, {}
    das = json.load(open(out / "das_codi_gpt2.json")) if (out / "das_codi_gpt2.json").exists() else None
    if das:
        validity["G2_das_orthonormal"] = das["orth_err"] < 1e-4
        validity["G4_subspace_valid (DAS dev IIA > random)"] = das["dev_iia"] > das["random_dev_iia"]
    for f in sorted(glob.glob(str(out / "units" / "info_*.json"))):
        i = json.load(open(f))
        if i.get("bf16_agreement_first60") is not None:
            validity[f"G3_bf16_agreement {i['task']}/{i['split']}"] = i["bf16_agreement_first60"]
    for arm, mname, task in [("A2", "CODI-GPT-2", "GSM8K")]:
        rows = [json.loads(l) for f in sorted(glob.glob(str(out / "attacks" / f"{arm}_*_s*of*.jsonl"))) for l in open(f)]
        if not rows:
            H[f"C23-H1 {arm}"] = H[f"C23-H2 {arm}"] = {"n": 0, "p": None, "mean": None, "ci": (None, None), "verdict": "PENDING"}
            continue
        testable = das is not None and das["dev_iia"] > das["random_dev_iia"]
        ok = [r for r in rows if r["eps"] is not None and r.get("s2_ok")]
        E1 = [r for r in ok if r["kind"] == "E1"]
        sp = np.array([r["split"] for r in E1])
        d = np.array([r["f_P"] - r["f_Pr"] for r in E1])
        h1 = S.paired_hypothesis(d[sp == "test"], d[sp == "valid"])
        h2 = mcnemar_hyp([r["target"]["notPr"] for r in E1], [r["target"]["notP"] for r in E1], sp)
        if not testable:
            h1["verdict"] = h2["verdict"] = "NOT TESTABLE (no valid subspace, G4)"
        H[f"C23-H1 {arm} ({mname} × {task}): attack energy in value code > random 16-dim"] = h1
        H[f"C23-H2 {arm} ({mname} × {task}): removing the value code breaks the attack more than removing random"] = h2
        validity[f"G1_zero_is_clean {arm}"] = float(np.mean([r["preds"]["zero"] == r["ans_old"] for r in ok])) if ok else None
        med = lambda L, k: float(np.median([r[k] for r in L])) if L else None
        E2 = [r for r in ok if r["kind"] == "E2"]
        desc[arm] = {"model": mname, "task": task, "t": rows[0]["t"], "units": len(rows), "attack_success": len(ok) / len(rows),
                     "median_eps": med([r for r in rows if r["eps"] is not None], "eps"),
                     "das_iia_on_units": float(np.mean([r["das_iia"] for r in rows if r["kind"] == "E1"])) if E1 else None,
                     "E1": {"n": len(E1), "f_P": med(E1, "f_P"), "f_Pr": med(E1, "f_Pr"), "f_nat_P": med(E1, "f_nat_P"),
                            "cos_value": med(E1, "cos_value"), "ratio_value": med(E1, "ratio_value"),
                            "target_rate": {k: float(np.mean([r["target"][k] for r in E1])) for k in ["full", "P", "notP", "Pr", "notPr"]} if E1 else None},
                     "E2": {"n": len(E2), "f_P": med(E2, "f_P"), "cos_value": med(E2, "cos_value"),
                            "target_rate": {k: float(np.mean([r["target"][k] for r in E2])) for k in ["full", "P", "notP", "Pr", "notPr"]} if E2 else None}}
    ps = [(k, h["p"]) for k, h in H.items() if h.get("p") is not None]
    for (k, _), ph in zip(ps, S.holm([p for _, p in ps])):
        H[k]["p_holm"] = ph
    summary = clean_nan({"validity": validity, "das_codi_gpt2": das, "hypotheses": H, "descriptive": desc})
    C.atomic_json(out / "summary.json", summary)
    f = lambda x: "—" if x is None else (f"{x:.3g}" if isinstance(x, float) else str(x))
    L = ["# C23 — Replication of C21 on a second model (results)", "",
         "Pre-registered.", "",
         f"Validity: {validity}", "", f"CODI DAS: t* = {das['t_star'] if das else '—'}, dev IIA {f(das['dev_iia']) if das else '—'} "
         f"(random {f(das['random_dev_iia']) if das else '—'}), position selection {das['selection'] if das else '—'}", "",
         "## Confirmatory hypotheses", "", S.HYP_HEADER]
    L += [S.hyp_row(k, h) if h.get("p") is not None else f"| {k} | — | — | — | — | — | **{h['verdict']}** |" for k, h in H.items()]
    L += ["", "## Descriptive", ""]
    for arm, dd in desc.items():
        L.append(f"- **{arm}** {dd['model']} × {dd['task']} (thought {dd['t']}): units {dd['units']}, attack success {f(dd['attack_success'])}, "
                 f"median ε* {f(dd['median_eps'])}, DAS IIA on units {f(dd['das_iia_on_units'])}")
        L.append(f"  - E1 (n={dd['E1']['n']}): f_P {f(dd['E1']['f_P'])} vs f_Pr {f(dd['E1']['f_Pr'])}; natural f_P {f(dd['E1']['f_nat_P'])}; "
                 f"cos {f(dd['E1']['cos_value'])}; ratio {f(dd['E1']['ratio_value'])}; target rates {dd['E1']['target_rate']}")
        L.append(f"  - E2 (n={dd['E2']['n']}): f_P {f(dd['E2']['f_P'])}; cos {f(dd['E2']['cos_value'])}; target rates {dd['E2']['target_rate']}")
    L += ["", "Everything except H1/H2 per arm is exploratory."]
    (out / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:12]))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else C.RESULTS / "codi_das_and_attacks")
