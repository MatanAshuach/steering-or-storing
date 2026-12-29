"""Registered analysis of the Llama window subspaces.

  python analyze_llama_window_das.py      # writes results/llama_window_das/{RESULTS.md,summary.json}
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "forward_utils"))
import latent_forward as C  # noqa: E402
from attack_engine import stats as S  # noqa: E402

OUT = C.RESULTS / "llama_window_das"
NAMES = ["t1", "t1_r32", "w12", "w123", "w12_rand", "w123_rand"]
STAGE_B_GAIN = 0.10  # Stage B launches only if w12 or w123 exceeds both t1 and t1_r32 by >= 10 points


def main():
    info = {n: json.load(open(OUT / f"code_{n}.json")) for n in NAMES if (OUT / f"code_{n}.json").exists()}
    iia = {n: {r["idx"]: r["correct"] for r in map(json.loads, open(OUT / f"iia_{n}.jsonl"))} for n in info}
    q = sorted(iia["t1"])
    assert all(sorted(v) == q for v in iia.values()), "held-out question sets differ"
    acc = {n: float(np.mean([iia[n][i] for i in q])) for n in info}
    g = {"orth_err_max": max(i["orth_err"] for i in info.values()),
         "zero_reproduces_clean_min": min(i["zero_reproduces_clean"] for i in info.values()),
         "random_controls_match": all(info[r]["positions"] == info[t]["positions"] and info[r]["rank"] == info[t]["rank"]
                                      for r, t in [("w12_rand", "w12"), ("w123_rand", "w123")] if r in info),
         "dev_disjoint": "by construction (C27 load_pairs: dev questions are removed from train)"}
    g["passed"] = g["orth_err_max"] < 1e-5 and g["zero_reproduces_clean_min"] == 1.0 and g["random_controls_match"]
    H = {}
    for name, (a, b) in {"C42-H1: IIA(w12) > IIA(t1)": ("w12", "t1"), "C42-H2: IIA(w12) > IIA(t1_r32)": ("w12", "t1_r32")}.items():
        n10, n01, p = S.mcnemar([iia[a][i] for i in q], [iia[b][i] for i in q])
        H[name] = dict(n=len(q), iia_a=acc[a], iia_b=acc[b], diff=acc[a] - acc[b], n10=n10, n01=n01, p=p)
    for k, p in zip(H, S.holm([h["p"] for h in H.values()])):
        H[k]["p_holm"] = p
        H[k]["verdict"] = "STRONG" if p < 0.01 else "SUPPORTED" if p < 0.05 else "NOT SUPPORTED"
    gain = {w: min(acc[w] - acc["t1"], acc[w] - acc["t1_r32"]) for w in ["w12", "w123"]}
    stage_b = any(v >= STAGE_B_GAIN for v in gain.values())
    C.atomic_json(OUT / "summary.json", {"gates": g, "iia": acc, "hypotheses": H, "window_gain_over_both": gain,
                                         "stage_b_criterion_met": stage_b,
                                         "selected_epoch": {n: info[n]["selected_epoch"] for n in info},
                                         "captured_displacement_share": {n: info[n]["captured_displacement_share"] for n in info}})
    f = lambda x: f"{x:.3f}"
    L = ["# C42 Stage A — Llama-1B Coconut window codes (results)", "",
         f"Pre-registered. Held-out questions: {len(q)}. "
         f"Validity gates passed: **{g['passed']}**.", "", "```", json.dumps(g, indent=1), "```", "",
         "## Confirmatory (paired exact McNemar, Holm over the two)", "",
         "| hypothesis | IIA a | IIA b | diff | a only / b only | p | p (Holm) | verdict |", "|---|---|---|---|---|---|---|---|"]
    L += [f"| {k} | {f(h['iia_a'])} | {f(h['iia_b'])} | {h['diff']:+.3f} | {h['n10']} / {h['n01']} | {S.fmt_p(h['p'])} | "
          f"{S.fmt_p(h['p_holm'])} | **{h['verdict']}** |" for k, h in H.items()]
    L += ["", "## All codes (descriptive)", "", "| code | positions | rank per thought | trained | IIA | selected epoch | "
          "captured share of the natural displacement per thought |", "|---|---|---|---|---|---|---|"]
    L += [f"| {n} | {i['positions']} | {i['rank']} | {i['trained']} | {f(acc[n])} | {i['selected_epoch']} | "
          + ", ".join(f"t{t}: {v:.2f}" for t, v in i["captured_displacement_share"].items()) + " |" for n, i in info.items()]
    L += ["", f"Window gain over both single-thought references (min over t1, t1_r32): "
          + "; ".join(f"{w} {v:+.3f}" for w, v in gain.items())
          + f". Stage B criterion (≥ {STAGE_B_GAIN:.2f}) met: **{stage_b}**",
          "", "Reading note: IIA is measured on the same held-out questions used for epoch selection (as registered); this "
          "favours every trained code equally and the untrained random windows not at all.", ""]
    (OUT / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
