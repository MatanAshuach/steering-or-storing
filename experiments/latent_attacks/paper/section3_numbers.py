"""Descriptive numbers stated in Section 3 and Appendix B, recomputed from the stored records (CPU, seconds).

  python section3_numbers.py

1. On how many included questions the excess (DAS share minus the mean share of the accepted matched controls) is
   positive (records of matched_controls, main run).
2. Energy share of the target-margin gradient at zero edit in the DAS subspace and in its matched controls, against the
   share of the final edits (records of logit_lens_controls, hidden-state-matched controls).
"""
import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "results"
ARMS = {"C21": "GPT-2 Coconut", "A2": "CODI-GPT-2", "L1": "Llama-3.2-1B Coconut"}


def jl(pattern):
    return [json.loads(l) for f in sorted(glob.glob(str(pattern))) for l in open(f)]


print("Excess > 0, question by question (included questions):")
for arm, name in ARMS.items():
    ex = []
    for r in jl(RES / "matched_controls_main" / f"{arm}_s*.jsonl"):
        if not (r["feasible"] and r["model_ok"] and sum(bool(g.get("accepted")) for g in r["gm"]) >= 2):
            continue
        u = r["units"].get("E1")
        if not u or not u.get("reproduced"):
            continue
        f = [a for a, g in zip(u["f_gm"], r["gm"]) if g.get("accepted") and a is not None]
        ex.append(u["f_das"] - float(np.mean(f)))
    print(f"  {name}: {sum(e > 0 for e in ex)} of {len(ex)} (mean excess {np.mean(ex):.3f})")

print("Target-margin gradient at zero edit vs final edits (share in DAS subspace / in matched controls):")
for arm, name in ARMS.items():
    g_das, g_ctl, f_das, f_ctl = [], [], [], []
    for r in jl(RES / "logit_lens_controls" / f"{arm}_s*.jsonl"):
        a = r.get("A")
        if not a or not (a["feasible"] and a["model_ok"]):
            continue
        cs = [c for c in a["cands"] if c.get("accepted")]
        if len(cs) < 2:
            continue
        f_das.append(r["f_das"]); f_ctl.append(float(np.mean([c["f"] for c in cs])))
        if r.get("g_share_das") is not None:
            g_das.append(r["g_share_das"]); g_ctl.append(float(np.mean([c["g_share"] for c in cs])))
    print(f"  {name}: gradient {np.mean(g_das):.2f} / {np.mean(g_ctl):.2f}; final edits {np.mean(f_das):.2f} / {np.mean(f_ctl):.2f}"
          f" ({len(f_das)} questions)")
