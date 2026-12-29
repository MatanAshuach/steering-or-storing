"""Analysis of random-perturbation propagation."""

import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from attack_engine.stats import HYP_HEADER, holm, hyp_row, paired_hypothesis  # noqa: E402

RES = os.environ.get("C5_RES", os.path.join(HERE, "results"))  # env: smoke tests only
MODELS = ["gpt2_coconut", "codi_gpt2", "llama_coconut"]
SPLITS = ["test", "valid"]
EPS, TS = [0.01, 0.03, 0.1, 0.3], [1, 2, 3, 4, 5]


def rows(m):
    out = []
    for f in sorted(glob.glob(os.path.join(RES, f"{m}_*_s*of*.jsonl"))):
        if re.search(r"_(test|valid)_s\d+of\d+\.jsonl$", f):
            out += [json.loads(l) for l in open(f)]
    return out


def main():
    L = ["# C5 — How perturbations propagate through the latent loop (results)", "",
         "Pre-registered; analysis code written before the results were seen.", ""]
    H = {}
    for m in MODELS:
        R = rows(m)
        if not R:
            continue
        L += [f"## {m} ({len(R)} units)", "", "Random directions: median gain G_{t→6} = d_6 / ε (relative deviation of thought 6 per unit "
              "relative perturbation) / share of units whose answer changes:", "",
              "| t | " + " | ".join(f"ε = {e}" for e in EPS) + " |", "|---|" + "---|" * len(EPS)]
        for t in TS:
            cells = []
            for e in EPS:
                g = [np.mean([x["dev"][-1] / e for x in r["rand"][f"{t}|{e}"]]) for r in R]
                ch = [np.mean([not x["ok"] for x in r["rand"][f"{t}|{e}"]]) for r in R]
                cells.append(f"{np.median(g):.3g} / {np.mean(ch):.2f}")
            L.append(f"| {t} | " + " | ".join(cells) + " |")
        L += ["", "Input (operand embeddings) perturbation: median relative deviation of thoughts 1 / 2 / 6 per unit ε; answer changes:", ""]
        for e in EPS:
            dv = np.array([[np.mean([x["dev"][u] for x in r["inp"][str(e)]]) for u in (0, 1, 5)] for r in R]) / e
            ch = np.mean([np.mean([not x["ok"] for x in r["inp"][str(e)]]) for r in R])
            L.append(f"- ε = {e}: {np.median(dv[:, 0]):.3g} / {np.median(dv[:, 1]):.3g} / {np.median(dv[:, 2]):.3g}; changed {ch:.2f}")
        L += ["", "Local Jacobian: median σ_max(J_{t→6}) (relative units) vs median random linear gain at ε = 0.01, and anisotropy (per-unit ratio):", ""]
        for t in [1, 2, 4]:
            sm = np.array([r["jac"][str(t)] for r in R])
            gr = np.array([np.mean([x["dev"][-1] / 0.01 for x in r["rand"][f"{t}|0.01"]]) for r in R])
            L.append(f"- t = {t}: σ_max {np.median(sm):.3g}, random gain {np.median(gr):.3g}, anisotropy {np.median(sm / np.maximum(gr, 1e-12)):.3g}; "
                     f"S2 violations (σ_max < random gain) {np.mean(sm < gr):.2f}")
        L.append("")
        # H3: log gain at eps 0.01, pooled over t
        d = {s: [float(np.mean([np.log(max(x["dev"][-1], 1e-12) / 0.01) for t in TS for x in r["rand"][f"{t}|0.01"]])) for r in R if r["split"] == s] for s in SPLITS}
        h = paired_hypothesis(d["test"], d["valid"], two_sided=True)
        h["verdict"] = h["verdict"].replace("positive", "amplification").replace("negative", "damping")
        H[f"C5-H3 ({m}): mean log G_(t→6) at ε = 0.01 vs 0 (two-sided)"] = h
        if m == "gpt2_coconut":
            d1, d2 = {s: [] for s in SPLITS}, {s: [] for s in SPLITS}
            for r in R:
                keys = [k for k in r["adv"]]
                if not keys:
                    continue
                d1[r["split"]].append(float(np.mean([np.mean([x["dlp"] for x in r["rand"][k]]) - r["adv"][k]["dlp"] for k in keys])))
                d2[r["split"]].append(float(np.mean([r["adv"][k]["dev"][-1] - np.mean([x["dev"][-1] for x in r["rand"][k]]) for k in keys])))
            H["C5-H1 (gpt2_coconut): Δlog P(gold), random − adversarial direction"] = paired_hypothesis(d1["test"], d1["valid"])
            H["C5-H2 (gpt2_coconut): d_6, adversarial − random direction"] = paired_hypothesis(d2["test"], d2["valid"])
            L += ["Adversarial (C1) vs random directions, matched norm (medians over units with a C1 success at t):", "",
                  "| t | ε | Δlog P(gold) adversarial | random | d_6 adversarial | random |", "|---|---|---|---|---|---|"]
            for t in TS:
                for e in EPS:
                    k = f"{t}|{e}"
                    rr = [r for r in R if k in r["adv"]]
                    if rr:
                        L.append(f"| {t} | {e} | {np.median([r['adv'][k]['dlp'] for r in rr]):+.3g} | {np.median([np.mean([x['dlp'] for x in r['rand'][k]]) for r in rr]):+.3g} | "
                                 f"{np.median([r['adv'][k]['dev'][-1] for r in rr]):.3g} | {np.median([np.mean([x['dev'][-1] for x in r['rand'][k]]) for r in rr]):.3g} |")
            L.append("")
    conf = [k for k in H if k.startswith("C5-H1") or k.startswith("C5-H2") or k.startswith("C5-H3")]
    for k, ph in zip(conf, holm([H[k]["p"] if H[k]["p"] is not None else 1 for k in conf])):
        H[k]["p_holm"] = ph
    L += ["## Hypotheses", "", "Signed so that > 0 = predicted direction (H3 two-sided: > 0 = amplification).", "", HYP_HEADER]
    L += [hyp_row(k, h) for k, h in H.items()]
    open(os.path.join(RES, "RESULTS.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
