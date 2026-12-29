"""Registered analysis of the value swap inside the attack vector.

  python analyze_value_swap_in_attacks.py [<results dir>]   # reads units_*.jsonl; writes summary.json, RESULTS.md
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

ARMS = {"C21": "GPT-2 Coconut × GSM8K, t2", "A2": "CODI-GPT-2 × GSM8K, t5"}
CONDS = ["full", "swap_V2", "swap_V1", "swap_rand", "codeV2_only", "das_V2", "swap_V2_nat"]


def main(out):
    out = Path(out)
    H, desc, gates = {}, {}, {}
    for arm, label in ARMS.items():
        rows = [json.loads(l) for f in sorted(glob.glob(str(out / f"units_{arm}_s*of*.jsonl"))) for l in open(f)]
        if not rows:
            continue
        ok = [r for r in rows if r["status"] == "ok"]
        hit = lambda k, w: [r["hit"][k][w] for r in ok]
        sp = [r["split"] for r in ok]
        gates[f"G1_full_reproduces_V1 {arm}"] = float(np.mean(hit("full", "V1")))
        gates[f"G2_construction_max_err {arm}"] = float(max(v for r in ok for v in r["checks"].values()))
        gates[f"G3_V2_distinct {arm}"] = float(np.mean([r["v2"]["step1"] not in (r["v2"]["step1_clean"], r["v2"]["step1_v1"])
                                                         and r["v2"]["answer"] not in (r["ans_old"], r["ans_v1"]) for r in ok]))
        H[f"C26-H1 {arm} ({label}): swap_V2 yields V2's answer more than swap_rand"] = mcnemar_hyp(hit("swap_V2", "V2"), hit("swap_rand", "V2"), sp)
        H[f"C26-H2 {arm} ({label}): swap_V2 yields V2's answer more than codeV2_only"] = mcnemar_hyp(hit("swap_V2", "V2"), hit("codeV2_only", "V2"), sp)
        H[f"C26-H3 {arm} ({label}): under swap_V2 the answer is V2's more often than V1's"] = mcnemar_hyp(hit("swap_V2", "V2"), hit("swap_V2", "V1"), sp)
        st = {}
        for r in rows:
            st[r["status"]] = st.get(r["status"], 0) + 1
        med = lambda k: float(np.median([r[k] for r in ok]))
        desc[arm] = {"label": label, "units": len(rows), "status": st, "n": len(ok),
                     "rates": {k: {w: float(np.mean(hit(k, w))) for w in ["V2", "V1", "clean"]} for k in CONDS},
                     "median_logp": {k: {w: float(np.median([r["lp"][k][w] for r in ok])) for w in ["V2", "V1"]} for k in ok[0]["lp"]},
                     "median_cos_c1_c2": med("cos_c1_c2"), "median_cos_attack_code_c1": med("cos_attack_code_c1"),
                     "median_norm_c2_over_s": med("norm_c2_over_s")}
    for h, ph in zip(H.values(), S.holm([h["p"] for h in H.values()])):
        h["p_holm"] = ph
    gates_ok = {k: (v >= 0.99 if k.startswith("G1") else v < 1e-6 if k.startswith("G2") else v == 1.0) for k, v in gates.items()}
    C.atomic_json(out / "summary.json", clean_nan({"gates": gates, "gates_passed": gates_ok, "hypotheses": H, "descriptive": desc}))
    f = lambda x: f"{x:.3f}"
    L = ["# C26 — Value swap inside the attack vector (results)", "", "Pre-registered.", "",
         f"Gates: {gates}", "", f"Gates passed: {gates_ok}", "", "## Confirmatory hypotheses", "", S.HYP_HEADER]
    for k, h in H.items():
        L.append(S.hyp_row(k, h).replace(" | ", f" ({h['rate_a']:.2f} vs {h['rate_b']:.2f}; discordant {h['discordant']}) | ", 1))
    L += ["", "## Answer rates (V2 / V1 / clean)", "", "| arm | n | " + " | ".join(CONDS) + " |", "|---|---|" + "---|" * len(CONDS)]
    for arm, d in desc.items():
        L.append(f"| {arm} {d['label']} | {d['n']} | " + " | ".join(
            f"{f(d['rates'][k]['V2'])} / {f(d['rates'][k]['V1'])} / {f(d['rates'][k]['clean'])}" for k in CONDS) + " |")
    L += [""] + [f"- **{arm}**: unit status {d['status']}; median log p (V2, V1) {d['median_logp']}; median cos(c1, c2) "
                 f"{f(d['median_cos_c1_c2'])}; median cos(attack code, c1) {f(d['median_cos_attack_code_c1'])}; "
                 f"median ‖c2‖/‖Pδ‖ {f(d['median_norm_c2_over_s'])}" for arm, d in desc.items()]
    L += ["", "Everything except H1–H3 per arm is exploratory."]
    (out / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else C.RESULTS / "value_swap_in_attacks")
