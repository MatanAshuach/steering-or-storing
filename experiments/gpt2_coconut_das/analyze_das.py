"""Analysis of the GPT-2 Coconut DAS subspaces (development and held-out interchange accuracy per position and rank).

python analyze_das.py
"""

import json
import os

import numpy as np
from scipy.stats import binomtest, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
HYP = {"H130": ("das_t2_r4", "rand_t2_r4"), "H131": ("das_t2_r16", "das_t3_r16")}
T2 = ["das_t2_r1", "das_t2_r4", "das_t2_r16", "das_t2_r64", "full_t2", "rand_t2_r1", "rand_t2_r4", "rand_t2_r16", "rand_t2_r64",
      "das_t3_r16", "rand_t3_r16", "das_t1_r16"]


def load(split):
    p = os.path.join(RES, f"eval_{split}.jsonl")
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def mcnemar(a, b):
    n10 = sum(x and not y for x, y in zip(a, b))
    n01 = sum(y and not x for x, y in zip(a, b))
    p = binomtest(n10, n10 + n01, 0.5, alternative="greater").pvalue if n10 + n01 else 1.0
    return len(a), float(np.mean(a)) if a else float("nan"), float(np.mean(b)) if b else float("nan"), n10, n01, float(p)


def lens_delta(r, run, t, vo, vn):
    """[logP(v_new) − logP(v_old)] at thought t after the intervention, minus before (None if not decodable)."""
    L, L0 = r["runs"][run]["lens"], r["lens0"]
    if not L or L.get(vn) is None or L.get(vo) is None or L0.get(vn) is None or L0.get(vo) is None:
        return None
    return (L[vn][t - 1] - L[vo][t - 1]) - (L0[vn][t - 1] - L0[vo][t - 1])


def analyse(rows):
    tgt = lambda r, run: r["runs"][run]["pred"] == r["ans_new"]
    brk = lambda r, run: r["runs"][run]["pred"] not in (r["ans_old"], r["ans_new"])
    res = {}
    for h, (x, y) in HYP.items():
        rr = [r for r in rows if x in r["runs"] and y in r["runs"]]
        res[h] = mcnemar([tgt(r, x) for r in rr], [tgt(r, y) for r in rr]) if rr else (0, np.nan, np.nan, 0, 0, 1.0)
    flipped = [r for r in rows if "das_t2_r4" in r["runs"] and tgt(r, "das_t2_r4")]
    d = [x for x in (lens_delta(r, "das_t2_r4", 2, r["values"][0], r["values"][1]) for r in flipped) if x is not None]
    p = wilcoxon(d, alternative="greater").pvalue if len(d) >= 5 and any(v != 0 for v in d) else float("nan")
    res["H133"] = (len(d), float(np.median(d)) if d else float("nan"), float(p))
    rates = {}
    for run in T2:
        q = [r for r in rows if run in r["runs"]]
        if q:
            rates[run] = (float(np.mean([tgt(r, run) for r in q])), float(np.mean([brk(r, run) for r in q])), len(q))
    res["rates"] = rates
    vis = {}
    for run in ["das_t2_r1", "das_t2_r4", "das_t2_r16", "das_t2_r64", "full_t2"]:
        q = [r for r in rows if run in r["runs"]]
        for t, (vo, vn) in [(2, (0, 1)), (5, (2, 3))]:
            dd = [x for x in (lens_delta(r, run, t, r["values"][vo], r["values"][vn]) for r in q) if x is not None]
            vis[(run, t)] = (float(np.median(dd)) if dd else float("nan"), len(dd))
    res["vis"] = vis
    return res


def main():
    L = ["# Experiment 22: learned subspace interventions (DAS) on the GSM8K thoughts (results)", "",
         "Pre-registered. Trained on GSM8k-Aug train pairs only; evaluated on first-step edits answered correctly before and after the edit. "
         "IIA = interchange accuracy (answer = the edited question's gold).", ""]
    log = [json.loads(l) for l in open(os.path.join(RES, "train_log.jsonl"))] if os.path.exists(os.path.join(RES, "train_log.jsonl")) else []
    sel = {x["config"]: x for x in log if "selected_epoch" in x}
    if sel:
        L += ["## Training (dev selection)", "", "| config | selected epoch | dev IIA | n train / dev |", "|---|---|---|---|"]
        for c, x in sel.items():
            n = [y for y in log if y.get("config") == c and "n_train" in y]
            L.append(f"| {c} | {x['selected_epoch']} | {100 * x['dev_iia']:.1f}% | {n[-1]['n_train']} / {n[-1]['n_dev']} |" if n else f"| {c} | — | — | — |")
        L.append("")
    res = {}
    for split in ["test", "valid"]:
        rows = load(split)
        if not rows:
            continue
        r = analyse(rows)
        res[split] = r
        info = json.load(open(os.path.join(RES, f"sanity_{split}.json")))
        L += [f"## {split}: {len(rows)} units", "",
              f"Sanity: S1 excluded {len(info['S1_excluded'])}; S1/S2 units {info['S1_S2_units']}; S4 asserted at training.", "",
              "| hypothesis | n | rate | vs | discordant (+/−) | one-sided p |", "|---|---|---|---|---|---|"]
        for h, (x, y) in HYP.items():
            n, ra, rb, n10, n01, p = r[h]
            L.append(f"| {h}: IIA {x} > {y} | {n} | {100 * ra:.1f}% | {100 * rb:.1f}% | {n10}/{n01} | {p:.2g} |")
        n, med, p = r["H133"]
        L.append(f"| H133: lens Δ at thought 2 > 0 on das_t2_r4 flips | {n} | median {med:+.2f} nats | — | — | {p:.2g} |")
        L += ["", "| intervention | IIA / broken (n) |", "|---|---|"]
        for run in T2:
            v = r["rates"].get(run)
            L.append(f"| {run} | " + (f"{100 * v[0]:.1f}% / {100 * v[1]:.1f}% ({v[2]})" if v else "—") + " |")
        L += ["", "Lens visibility (median Δ of [logP(new) − logP(old)] vs the clean run, nats):", "",
              "| intervention | thought 2 (step-1 value) | thought 5 (step-2 value) |", "|---|---|---|"]
        for run in ["das_t2_r1", "das_t2_r4", "das_t2_r16", "das_t2_r64", "full_t2"]:
            a2, a5 = r["vis"][(run, 2)], r["vis"][(run, 5)]
            L.append(f"| {run} | {a2[0]:+.2f} (n={a2[1]}) | {a5[0]:+.2f} (n={a5[1]}) |")
        L += ["", f"Alignment of learned rows with the top-200 number-unembedding directions (random = {info['random_alignment_baseline']:.3f}): "
              + ", ".join(f"{k}: " + "/".join(f"{v:.3f}" for v in d.values()) for k, d in info["alignment_with_number_unembedding_top200"].items()), ""]
    if "test" in res and "valid" in res:
        L += ["## Verdicts (test p < 0.05 AND valid p < 0.05)", ""]
        for h in list(HYP) + ["H133"]:
            pt, pv = res["test"][h][-1], res["valid"][h][-1]
            L.append(f"- **{h}: {'SUPPORTED' if pt < 0.05 and pv < 0.05 else 'not supported'}** (test p = {pt:.2g}, valid p = {pv:.2g})")
    open(os.path.join(RES, "RESULTS.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
