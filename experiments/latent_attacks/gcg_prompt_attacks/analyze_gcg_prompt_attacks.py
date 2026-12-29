"""Outcomes of the prompt-level GCG attacks.

python analyze_gcg_prompt_attacks.py
"""

import glob
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("C4_RES", os.path.join(HERE, "results"))  # env: smoke tests only
L_GRID = [1, 2, 4, 12]
QUANT = re.compile(r"\b(half|halves|double|doubled|twice|triple|third|quarter|percent|dozen|zero|one|two|three|four|five|six|seven|"
                   r"eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|"
                   r"forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million)\b", re.I)


def rate(x):
    return f"{np.mean(x):.3f} ({int(np.sum(x))}/{len(x)})"


def main():
    rows = [json.loads(l) for s in ["test", "valid"]
            for f in sorted(glob.glob(os.path.join(RES, f"coconut_{s}_s*of*.jsonl"))) if "_debug" not in f for l in open(f)]
    ok = [r for r in rows if r["success"]]
    L = ["# C4 — Prompt-level GCG attacks on GPT-2 Coconut (results)", "",
         "| n | success (any L ≤ 12) | L* = 1 | L* = 2 | L* = 4 | L* = 12 | median steps at L* | contains number / quantity word |",
         "|---|---|---|---|---|---|---|---|",
         f"| {len(rows)} | {rate([r['success'] for r in rows])} | " +
         " | ".join(f"{np.mean([r['L_star'] == l for r in rows]):.3f}" for l in L_GRID) +
         f" | {np.median([r['steps'] for r in ok]):.0f} | {rate([bool(QUANT.search(r['adv'])) for r in ok])} |",
         "", "## Examples of successful spans (first 8)", ""]
    L += [f"- {r['uid']} (L* = {r['L_star']}, {r['steps']} steps): `{r['adv']}` → {r['pred']}" for r in ok[:8]]
    open(os.path.join(RES, "RESULTS.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
