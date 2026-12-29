"""Sensitivity of the excess to the matching tolerance (stored records only).

  python analyze_matching_tolerance.py      # writes results/matching_tolerance/{RESULTS.md,summary.json}
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "forward_utils"))
import latent_forward as C  # noqa: E402
from attack_engine import stats as S  # noqa: E402

SRC = C.RESULTS / "matched_controls_main"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else C.RESULTS / "matching_tolerance"
ARMS = {"C21": "GPT-2 Coconut", "A2": "CODI-GPT-2", "L1": "Llama-1B Coconut"}
PAIRS = [(0.25, 0.10), (0.15, 0.10), (0.10, 0.05)]  # first = registered C34 rule
ACC_MODEL = 0.10


def rows(arm):
    return [json.loads(l) for f in sorted(glob.glob(str(SRC / f"{arm}_s*of*.jsonl"))) for l in open(f)]


def accepted(r, mx, tr):
    return [g["k"] for g in r["gm"] if g.get("built") and g["err_max"] <= mx and g["err_trace"] <= tr]


def excess(r, ks):
    u = r["units"]["E1"]
    return u["f_das"] - float(np.mean([u["f_gm"][k] for k in ks]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for arm, label in ARMS.items():
        R = rows(arm)
        res[arm] = {"label": label, "questions": len(R), "tolerance": {}}
        for mx, tr in PAIRS:
            inc = [(r, accepted(r, mx, tr)) for r in R if r["feasible"] and r["model_err"] <= ACC_MODEL]
            inc = [(r, ks) for r, ks in inc if len(ks) >= 2]
            d = {"test": [], "valid": []}
            for r, ks in inc:
                d[r["qid"].split("-")[0]].append(excess(r, ks))
            h = S.paired_hypothesis(d["test"], d["valid"])
            res[arm]["tolerance"][f"{mx}/{tr}"] = {"included": len(inc), "mean": h["mean"], "ci": h["ci"], "p": h["p"],
                                                    "verdict": h["verdict"]}
        mx, tr = PAIRS[0]
        inc = [(r, accepted(r, mx, tr)) for r in R if r["feasible"] and r["model_err"] <= ACC_MODEL]
        inc = [(r, ks) for r, ks in inc if len(ks) >= 2]
        ex = [excess(r, ks) for r, ks in inc]
        q_err = [float(np.mean([g["err_max"] for g in r["gm"] if g["k"] in ks])) for r, ks in inc]
        m_err = [r["model_err"] for r, _ in inc]
        res[arm]["rho_excess_vs_mean_err_max"] = float(spearmanr(ex, q_err).correlation)
        res[arm]["rho_excess_vs_model_err"] = float(spearmanr(ex, m_err).correlation)
        base = res[arm]["tolerance"][f"{mx}/{tr}"]["mean"]
        strict = res[arm]["tolerance"][f"{PAIRS[-1][0]}/{PAIRS[-1][1]}"]
        res[arm]["strict_change_fraction"] = (strict["mean"] - base) / base if strict["mean"] is not None else None
    C.atomic_json(OUT / "summary.json", res)
    f = lambda x: "—" if x is None else f"{x:.3g}"
    L = ["# C46 — sensitivity of the excess to the matching tolerance (results)", "",
         "Pre-registered. Stored C34 expansion records; no forward passes.", "",
         "## A. Stricter acceptance (max / trace tolerance; first row = registered rule)", "",
         "| model | tolerance | included questions | mean excess [95% CI] | p (pooled) | verdict |", "|---|---|---|---|---|---|"]
    for arm, v in res.items():
        for k, t in v["tolerance"].items():
            ci = t["ci"]
            L.append(f"| {v['label']} | {k} | {t['included']} / {v['questions']} | {f(t['mean'])} [{f(ci[0])}, {f(ci[1])}] | "
                     f"{f(t['p'])} | {t['verdict']} |")
    L += ["", "## B. Excess against match quality (registered inclusions; Spearman)", "",
          "| model | ρ(excess, mean err_max of accepted candidates) | ρ(excess, gain-model error) | change of mean excess under the strictest pair |",
          "|---|---|---|---|"]
    for arm, v in res.items():
        L.append(f"| {v['label']} | {f(v['rho_excess_vs_mean_err_max'])} | {f(v['rho_excess_vs_model_err'])} | "
                 f"{f(100 * v['strict_change_fraction']) if v['strict_change_fraction'] is not None else '—'}% |")
    (OUT / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
