"""Analysis of accuracy against the number of thoughts."""

import json
import math
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest, mannwhitneyu, norm, spearmanr
from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.model_utils import COCONUT_DIR, MODEL_ID  # noqa: E402
from common.plot_style import ORDINAL, SERIES, setup  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
SPLITS = ["test", "valid"]
KS = [f"k{k}" for k in range(7)]
Q_FDR, ALPHA_CONFIRM = 0.10, 0.05
FEATURES = ["n_gold_steps", "n_ops_add", "n_ops_sub", "n_ops_mul", "n_ops_div",
            "log10_max_abs_value", "n_numbers_question", "question_tokens"]
NUM_RE = re.compile(r"-?\d*\.?\d+")


def gsm_features(ex, tok):
    steps = ex["steps"]
    exprs = [s.strip("<>").split("=")[0] for s in steps]
    vals = [abs(float(x)) for s in steps for x in NUM_RE.findall(s)]
    try:
        vals.append(abs(float(ex["answer"].replace(",", ""))))
    except ValueError:
        pass
    return {
        "n_gold_steps": len(steps),
        "n_ops_add": sum(e.count("+") for e in exprs),
        "n_ops_sub": sum(len(re.findall(r"(?<=[\d)])-", e)) for e in exprs),
        "n_ops_mul": sum(e.count("*") for e in exprs),
        "n_ops_div": sum(e.count("/") for e in exprs),
        "log10_max_abs_value": math.log10(max(vals) + 1) if vals else 0.0,
        "n_numbers_question": len(NUM_RE.findall(ex["question"].replace(",", ""))),
        "question_tokens": len(tok.encode(ex["question"] + "\n")),
    }


def group(c6, c0):
    return "LI" if c6 and c0 else "LD" if c6 else "LH" if c0 else "BW"


def bh(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    q = np.empty_like(p)
    prev = 1.0
    for rank, i in reversed(list(enumerate(order, start=1))):
        prev = min(prev, p[i] * len(p) / rank)
        q[i] = prev
    return q


def logistic(x, y):
    """Logistic regression y ~ 1 + x by IRLS; returns (beta, se, p) for the slope."""
    X = np.column_stack([np.ones_like(x, dtype=float), x.astype(float)])
    b = np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ b))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None])
        step = np.linalg.solve(H, X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-10:
            break
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    z = b[1] / se[1]
    return b[1], se[1], 2 * norm.sf(abs(z))


def load(split, tok):
    data = json.load(open(os.path.join(COCONUT_DIR, "data", f"gsm_{split}.json")))
    with open(os.path.join(RES, split, "per_example.jsonl")) as f:
        rows = [json.loads(l) for l in f]
    recs = []
    for ex, r in zip(data, rows):
        k_min = None
        if r["k6"]["gen_correct"]:
            k_min = 6
            for k in range(6, -1, -1):
                if r[f"k{k}"]["gen_correct"]:
                    k_min = k
                else:
                    break
        recs.append({"split": split, "idx": r["idx"], **gsm_features(ex, tok),
                     "group": group(r["k6"]["gen_correct"], r["k0"]["gen_correct"]), "k_min": k_min,
                     **{f"acc_{c}": r[c]["gen_correct"] for c in KS + ["q_only"]},
                     **{f"textsteps_{c}": r[c]["n_text_steps"] for c in KS + ["q_only"]},
                     "pred_k0": r["k0"]["pred"], "pred_k6": r["k6"]["pred"], "answer": r["answer"]})
    return pd.DataFrame(recs), rows


def compare(df, directions=None):
    a, b = df[df.group == "LD"], df[df.group == "LI"]
    out = []
    for f in FEATURES:
        alt = "two-sided" if directions is None else ("greater" if directions[f] > 0 else "less")
        res = mannwhitneyu(a[f], b[f], alternative=alt)
        out.append({"feature": f, "mean_LD": a[f].mean(), "mean_LI": b[f].mean(),
                    "rank_biserial": 2 * res.statistic / (len(a) * len(b)) - 1, "p": res.pvalue})
    out = pd.DataFrame(out)
    out["q_BH"] = bh(out.p)
    return out


def md(df, cols):
    s = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for _, r in df.iterrows():
        s += "| " + " | ".join(f"{r[c]:.3g}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |\n"
    return s


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    frames, raw = {}, {}
    for s in SPLITS:
        frames[s], raw[s] = load(s, tok)
    df = pd.concat(frames.values(), ignore_index=True)
    df.to_csv(os.path.join(RES, "per_example_features.csv"), index=False)
    L = ["# Experiment 3 — Latent necessity on GSM8K: results", "",
         "Checkpoint `connordilgren-gpt2-gsm8k-coconut/checkpoint_33` (c_thought=2, 6 latents = first 3 steps). "
         "Greedy, max_new_tokens=64, answer extraction as in `run.py`. Only k changes between columns.", ""]

    # sanity: reference run.py predictions
    ref_path = os.path.join(HERE, "reference_runpy", "predictions.jsonl")
    with open(ref_path) as f:
        ref = {r["idx"]: r for r in map(json.loads, f)}
    same = sum(ref[r["idx"]]["answer_output"] == r["k6"]["pred"] for r in raw["test"])
    ref_acc = np.mean([r["correct"] for r in ref.values()])
    L += ["## Sanity check", "",
          f"- Original `run.py` (official coconut/run.py evaluation, stored in `reference_runpy/`): {100 * ref_acc:.1f}% on test. "
          f"Our k6 predictions identical on **{same}/{len(raw['test'])}** examples.", ""]

    # accuracy table
    L += ["## Accuracy (%) per condition", "", "| split | " + " | ".join(KS) + " | q_only |", "|---|" + "---|" * 8]
    acc = {}
    for s, d in frames.items():
        acc[s] = [100 * d[f"acc_{c}"].mean() for c in KS + ["q_only"]]
        L.append(f"| {s} (n={len(d)}) | " + " | ".join(f"{a:.1f}" for a in acc[s]) + " |")
    L += ["", "## k6 vs k0 (number of examples)", "",
          "| split | both correct (LI) | k6 only (**LD**) | k0 only (LH) | both wrong | McNemar exact p |", "|---|---|---|---|---|---|"]
    for s, d in frames.items():
        c = d.group.value_counts()
        disc = c.get("LD", 0) + c.get("LH", 0)
        p = binomtest(c.get("LD", 0), disc, 0.5).pvalue if disc else 1.0
        L.append(f"| {s} | {c.get('LI', 0)} | {c.get('LD', 0)} | {c.get('LH', 0)} | {c.get('BW', 0)} | {p:.2g} |")

    # H4: compensation in text
    L += ["", "## H4 — do fewer thoughts make the model write more steps in language?", "",
          "Mean number of `<<…>>` calculations written after the thoughts:", "",
          "| split | " + " | ".join(KS) + " | q_only |", "|---|" + "---|" * 8]
    for s, d in frames.items():
        L.append(f"| {s} | " + " | ".join(f"{d[f'textsteps_{c}'].mean():.2f}" for c in KS + ["q_only"]) + " |")

    # H1-GSM + features
    L += ["", "## H1-GSM and features — LD vs LI (Mann–Whitney, BH-FDR q<0.10 on test; one-sided confirmation on valid)", ""]
    test, valid = frames["test"], frames["valid"]
    n_ld = (test.group == "LD").sum()
    if n_ld >= 3:
        rt = compare(test)
        rt.to_csv(os.path.join(RES, "ld_vs_li_test.csv"), index=False)
        L += [f"**Test** (LD n={n_ld}, LI n={(test.group == 'LI').sum()}):", "",
              md(rt.sort_values("p"), ["feature", "mean_LD", "mean_LI", "rank_biserial", "p", "q_BH"])]
        sig = rt[rt.q_BH < Q_FDR]
        if len(sig) and (valid.group == "LD").sum() >= 3:
            dirs = dict(zip(rt.feature, np.sign(rt.rank_biserial)))
            rv = compare(valid, dirs)
            rv = rv[rv.feature.isin(sig.feature)].copy()
            rv["replicated"] = rv.p < ALPHA_CONFIRM
            L += [f"**Confirmation on valid** (LD n={(valid.group == 'LD').sum()}):", "",
                  md(rv, ["feature", "mean_LD", "mean_LI", "rank_biserial", "p", "replicated"])]
        else:
            L += ["No feature passed FDR on test → nothing to confirm.", ""]
        for s, d in frames.items():
            sub = d[d.acc_k6]
            b, se, p = logistic(sub.n_gold_steps.values, (sub.group == "LD").values.astype(float))
            L.append(f"- Logistic regression LD ~ n_gold_steps among k6-correct, **{s}**: slope {b:.3f} ± {se:.3f} (log-odds per step), p = {p:.2g}, n = {len(sub)}.")
    else:
        L += [f"Only {n_ld} LD examples on test — not enough for the group comparison.", ""]

    L += ["", "## LD rate and accuracy by number of gold steps (test+valid pooled)", "",
          "| gold steps | n | acc k0 | acc k6 | LD (% of all) | LH (% of all) |", "|---|---|---|---|---|---|"]
    by = []
    for n, d in df.groupby("n_gold_steps"):
        by.append((n, len(d), 100 * d.acc_k0.mean(), 100 * d.acc_k6.mean(), 100 * (d.group == "LD").mean(), 100 * (d.group == "LH").mean()))
        L.append(f"| {n} | {len(d)} | {by[-1][2]:.1f} | {by[-1][3]:.1f} | {by[-1][4]:.1f} | {by[-1][5]:.1f} |")
    km = df[df.k_min.notna()]
    rho, p = spearmanr(km.n_gold_steps, km.k_min)
    L += ["", f"`k_min` (stable-match point) distribution among k6-correct (pooled): {km.k_min.value_counts().sort_index().astype(int).to_dict()}; "
          f"Spearman(k_min, n_gold_steps) = {rho:.3f} (p = {p:.2g})."]

    with open(os.path.join(RES, "RESULTS.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))

    # figures
    plt = setup()
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for i, s in enumerate(SPLITS):
        ax.plot(range(7), acc[s][:7], marker="o", color=SERIES[i], label=f"{s} (n={len(frames[s])})")
        ax.plot([-1.2], [acc[s][7]], marker="o", color=SERIES[i], ls="none")
    ax.set_xticks([-1.2] + list(range(7)), ["no\nmarkers"] + [str(k) for k in range(7)])
    ax.set_xlabel("number of continuous thoughts k  (k=6 = trained setting)")
    ax.set_ylabel("accuracy (%)")
    ax.set_title("GSM8K accuracy vs. number of continuous thoughts")
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(os.path.join(RES, "fig_accuracy_vs_k.png"))

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ns = [b[0] for b in by]
    ax.bar(ns, [b[4] for b in by], color=SERIES[0], width=0.6)
    for n, b in zip(ns, by):
        ax.text(n, b[4] + 0.3, f"n={b[1]}", ha="center", fontsize=7, color="#6b6a64")
    ax.set_xlabel("number of gold reasoning steps")
    ax.set_ylabel("latent-dependent examples (% of all)")
    ax.set_title("How often are the thoughts needed, by problem depth?")
    fig.savefig(os.path.join(RES, "fig_ld_rate_by_steps.png"))
    print("saved figures")


if __name__ == "__main__":
    main()
