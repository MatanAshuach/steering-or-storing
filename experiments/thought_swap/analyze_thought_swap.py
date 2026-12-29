"""Analysis of the thought-swap experiment.

python analyze_thought_swap.py
"""

import json
import os

import numpy as np
from scipy.stats import binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
# clean test accuracy of each checkpoint measured outside this experiment (S0 reference)
GSM = {"gsm_gpt2_coconut": 33.1, "gsm_llama_coconut": 35.8, "gsm_codi_gpt2": 41.8, "gsm_simcot_gpt2": 39.5}
SPLITS = ("test", "valid")


def load(tag, split):
    p = os.path.join(RES, f"raw_{tag}_{split}.jsonl")
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else None


def s0(tag, split):
    return json.load(open(os.path.join(RES, f"s0_{tag}_{split}.json")))["accuracy"]


def basic(rows):
    acc_o = 100 * np.mean([r["pred_orig"] == r["gold"] for r in rows])
    acc_s = 100 * np.mean([r["pred_swap"] == r["gold"] for r in rows])
    ir = 100 * np.mean([r["pred_swap"] != r["pred_orig"] for r in rows])
    return acc_o, acc_s, ir


def gsm_tests(rows):
    n10 = sum(r["pred_orig"] == r["gold"] and r["pred_swap"] != r["gold"] for r in rows)
    n01 = sum(r["pred_orig"] != r["gold"] and r["pred_swap"] == r["gold"] for r in rows)
    p = binomtest(n10, n10 + n01, 0.5, alternative="greater").pvalue if n10 + n01 else 1.0
    dg = np.mean([r["lp_gold_swap"] - r["lp_gold_orig"] for r in rows])
    dd = np.mean([r["lp_alt_swap"] - r["lp_alt_orig"] for r in rows if r["donor_gold"] != r["gold"]])
    return {"n10": n10, "n01": n01, "p373": p, "dlp_gold": dg, "dlp_donor": dd}


def main():
    L = ["# Experiment 37: thought swap (results)", "",
         "Pre-registered. Swap = all latent thoughts replaced by those of a random other question (one seeded "
         "derangement). IR = answer changed.", ""]
    verdicts = []
    L += ["## GSM8K", "", "| model | split | S0 (ref) | acc before → after | IR | McNemar n10/n01 | H373 p | mean Δ log P(gold) | mean Δ log P(donor's answer) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for tag, ref in GSM.items():
        res = {}
        for split in SPLITS:
            rows = load(tag, split)
            if rows is None:
                continue
            acc = s0(tag, split)
            ok = abs(acc - ref) <= 2.0 if split == "test" else True
            a0, a1, ir = basic(rows)
            t = gsm_tests(rows)
            res[split] = (a0, a1, t, ok)
            L.append(f"| {tag} | {split} | {acc:.1f} ({ref}){'' if ok else ' FAIL'} | {a0:.1f} → {a1:.1f} | {ir:.1f}% | {t['n10']}/{t['n01']} | {t['p373']:.2g} | {t['dlp_gold']:+.2f} | {t['dlp_donor']:+.2f} |")
        if len(res) == 2 and res["test"][3]:
            h373 = all(res[s][2]["p373"] < 0.05 and res[s][0] - res[s][1] >= 5 for s in res)
            verdicts.append(f"- {tag}: H373 (swap not harmless on GSM8K) **{'SUPPORTED' if h373 else 'not supported'}**")
    L += ["", "## Verdicts (discovery AND confirmation split)", ""] + verdicts
    open(os.path.join(RES, "RESULTS.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
