"""Analysis of the minimal targeted attacks on the thoughts.

python analyze_gpt2_coconut_attacks.py      -> results/RESULTS.md, results/summary.json
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from attack_engine import results_io as IO  # noqa: E402
from attack_engine.engine import EPS_CENSOR, EPS_GRID  # noqa: E402
from attack_engine.stats import HYP_HEADER, boot_ci, holm, hyp_row, log_eps, paired_hypothesis  # noqa: E402

RES = os.environ.get("C1_RES", os.path.join(HERE, "results"))  # env: smoke tests only
LOCS = ["th1", "th2", "th3", "th4", "th5", "th6", "th_all", "in_op", "in_ctx", "in_start"]
SPLITS = ["test", "valid"]
COARSE = EPS_GRID[::2]


def spread():
    """Natural spread of each thought and of the number-token embeddings over GSM8K training questions."""
    return json.load(open(os.path.join(RES, "spread.json")))


def le(r, loc):
    return log_eps(r["res"][loc]["eps"], EPS_CENSOR)


def nat(r, loc, sp):
    """eps* on the natural-spread scale (abs norm / spread); censored -> +inf (ranked highest)."""
    res = r["res"][loc]
    if res["eps"] is None:
        return np.inf
    s = sp["in_op"] if loc == "in_op" else sp[loc if loc != "th_all" else "th2"]
    return float(np.mean(res["abs_norm"])) / s


def finite_diff(a, b):
    """a - b with +inf handled by ranking: inf - finite = large positive, finite - inf = large negative, inf - inf = 0."""
    out = []
    for x, y in zip(a, b):
        if np.isinf(x) and np.isinf(y):
            out.append(0.0)
        elif np.isinf(x):
            out.append(1e6)
        elif np.isinf(y):
            out.append(-1e6)
        else:
            out.append(np.log(x) - np.log(y))
    return out


def main():
    rows = {s: IO.load_rows(RES, "gpt2_coconut", s) for s in SPLITS}
    san = [json.load(open(os.path.join(RES, f))) for f in sorted(os.listdir(RES)) if f.startswith("sanity_gpt2_coconut") and "debug" not in f]
    L = ["# C1 — Targeted and persistent tampering of the continuous thoughts (results)", "",
         "Pre-registered; analysis code written before the results were seen. GPT-2 Coconut, GSM8K.", ""]
    L += ["## Sanity", "", "| split / shard | both-correct | attacked | S1 mismatches | S2 failures | minutes |", "|---|---|---|---|---|---|"]
    for s in san:
        L.append(f"| {s['split']} | {s['both_correct']} | {s['attacked']} | {s['S1_fail']} | {s['S2_fail']} | {s['minutes']} |")
    allr = rows["test"] + rows["valid"]
    L += ["", f"Units attacked: test {len(rows['test'])}, valid {len(rows['valid'])}.", ""]

    # success curves
    L += ["## Success curves (fraction of units with ε* ≤ ε; pooled test + valid)", "",
          "| location | kind | n | " + " | ".join(str(e) for e in EPS_GRID) + " | median ε* [95% CI] |",
          "|---|---|---|" + "---|" * len(EPS_GRID) + "---|"]
    summ = {"curves": {}}
    for loc in LOCS:
        for kind in ["E1", "E2", "all"]:
            rr = [r for r in allr if kind == "all" or r["kind"] == kind]
            if not rr:
                continue
            e = np.array([r["res"][loc]["eps"] if r["res"][loc]["eps"] is not None else np.inf for r in rr])
            cur = [float((e <= g + 1e-9).mean()) for g in EPS_GRID]
            ci = boot_ci(e, np.median)
            med = np.median(e)
            summ["curves"][f"{loc}|{kind}"] = cur
            L.append(f"| {loc} | {kind} | {len(rr)} | " + " | ".join(f"{c:.2f}" for c in cur) +
                     f" | {med:.3g} [{ci[0]:.3g}, {ci[1]:.3g}] |")
    L += ["", "ε* = inf means no success within the grid (censored).", ""]

    # random controls
    L += ["## Random-direction controls (pooled): target produced / answer changed", "",
          "| location | " + " | ".join(str(e) for e in COARSE) + " |", "|---|" + "---|" * len(COARSE)]
    for loc in LOCS:
        cells = []
        for k in range(len(COARSE)):
            tgt = np.mean([r["res"][loc]["rand_pred"][k] == r["ans_new"] for r in allr])
            chg = np.mean([r["res"][loc]["rand_pred"][k] != r["ans_old"] for r in allr])
            cells.append(f"{tgt:.2f} / {chg:.2f}")
        L.append(f"| {loc} | " + " | ".join(cells) + " |")
    L.append("")

    # hypotheses
    H = {}
    d = lambda kind, a, b: {s: [le(r, a) - le(r, b) for r in rows[s] if r["kind"] == kind] for s in SPLITS}
    x = d("E1", "th3", "th2")
    H["C1-H1a: E1 ε*(th2) < ε*(th3)"] = paired_hypothesis(x["test"], x["valid"])
    x = d("E2", "th3", "th5")
    H["C1-H1b: E2 ε*(th5) < ε*(th3)"] = paired_hypothesis(x["test"], x["valid"])
    vt = lambda r: "th2" if r["kind"] == "E1" else "th5"
    x = {s: [le(r, vt(r)) - le(r, "in_op") for r in rows[s]] for s in SPLITS}
    H["C1-H2: log ε*(value thought) − log ε*(in_op), own-norm scale (two-sided)"] = paired_hypothesis(x["test"], x["valid"], two_sided=True)
    sp = spread()
    x = {s: finite_diff([nat(r, vt(r), sp) for r in rows[s]], [nat(r, "in_op", sp) for r in rows[s]]) for s in SPLITS}
    h2b = paired_hypothesis(x["test"], x["valid"], two_sided=True)
    h2b["mean"], h2b["ci"] = h2b["median"], (None, None)  # censored codes make the mean meaningless; report the median
    H["(C1-H2 secondary) natural-spread scale (two-sided; median shown)"] = h2b

    def lens_diff(s, loc):
        out = []
        for r in rows[s]:
            res = r["res"][loc]
            if res["eps"] is None or res.get("lens") is None or r.get("lens_natural") is None:
                continue
            m = 1 if r["kind"] == "E1" else 4
            out.append((r["lens_natural"][m] - r["lens_clean"][m]) - (res["lens"][m] - r["lens_clean"][m]))
        return out
    H["C1-H3: lens shift natural − attack (th_all), nats"] = paired_hypothesis(lens_diff("test", "th_all"), lens_diff("valid", "th_all"))
    H["(C1-H3 secondary) same for in_op"] = paired_hypothesis(lens_diff("test", "in_op"), lens_diff("valid", "in_op"))

    conf = [k for k in H if k.startswith("C1-H")]
    for k, ph in zip(conf, holm([H[k]["p"] if H[k]["p"] is not None else 1.0 for k in conf])):
        H[k]["p_holm"] = ph
    L += ["## Hypotheses", "", "Differences are signed so that > 0 = the predicted direction (two-sided: as defined).", "", HYP_HEADER]
    L += [hyp_row(k, h) for k, h in H.items()]
    L.append("")

    # exploratory: th_all vs best single thought; lens table
    L += ["## Exploratory", ""]
    best_single = [min(le(r, f"th{t}") for t in range(1, 7)) for r in allr]
    L.append(f"- th_all vs the best single thought (log ε*, pooled): median difference "
             f"{np.median(np.array([le(r, 'th_all') for r in allr]) - np.array(best_single)):+.3f}.")
    for loc in ["th_all", "in_op", "th2", "th5"]:
        for kind, m in [("E1", 1), ("E2", 4)]:
            v = [(r["res"][loc]["lens"][m] - r["lens_clean"][m]) for r in allr
                 if r["kind"] == kind and r["res"][loc]["eps"] is not None and r["res"][loc].get("lens") is not None]
            nv = [(r["lens_natural"][m] - r["lens_clean"][m]) for r in allr if r["kind"] == kind and r.get("lens_natural") is not None]
            if v:
                L.append(f"- lens shift at thought {m + 1} ({kind}, {loc} attacks): median {np.median(v):+.2f} nats "
                         f"(natural edit {np.median(nv):+.2f}); share > 0: {np.mean(np.array(v) > 0):.2f} (natural {np.mean(np.array(nv) > 0):.2f}), n = {len(v)}.")
    L.append("")
    summ["hypotheses"] = H
    open(os.path.join(RES, "RESULTS.md"), "w").write("\n".join(L) + "\n")
    json.dump(summ, open(os.path.join(RES, "summary.json"), "w"), indent=1, default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
