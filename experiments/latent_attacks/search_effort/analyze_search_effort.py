"""Registered analysis of the search-effort check.

  python analyze_search_effort.py [<results dir>]
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "forward_utils"))
import latent_forward as C  # noqa: E402
from attack_engine import stats as S  # noqa: E402
from attack_engine.engine import EPS_CENSOR  # noqa: E402

ARMS = {"C21": "GPT-2 Coconut × GSM8K, t2", "A2": "CODI-GPT-2 × GSM8K, t5"}
STEPS = [20, 60, 120]
C32 = C.RESULTS / "restricted_routes"
GATE = 0.90


def jl(pattern):
    return [json.loads(l) for f in sorted(glob.glob(str(pattern))) for l in open(f)]


def le(e):
    return float(np.log(e if e is not None else EPS_CENSOR))


def gap(r, k):
    return le(r["routes"][f"gm16_k{k}"]["eps"]) - le(r["routes"][f"das_k{k}"]["eps"])


def main(out):
    out = Path(out)
    H1, desc, gates = {}, {}, {}
    for arm, label in ARMS.items():
        rows = [r for r in jl(out / f"{arm}_s*of*.jsonl")]
        if not rows:
            continue
        ok = [r for r in rows if r["rebuilt"]]
        c32 = {r["uid"]: r for r in jl(C32 / f"units_{arm}_k20_s*of*.jsonl")}
        g1 = [abs(r["code_err"] - r["stored"]["code_err"]) <= 1e-6 and abs(r["err_max"] - r["stored"]["err_max"]) <= 0.02 for r in ok]
        g2_gm = [r["routes"]["gm16_k20"]["eps"] == r["stored"]["gm16_eps_k20"] for r in ok]
        g2_das = [r["routes"]["das_k20"]["eps"] == c32[r["uid"]]["route"]["das"]["eps"] for r in ok if r["uid"] in c32]
        rate = lambda v: float(np.mean(v)) if v else 0.0
        gates[arm] = {"questions": len(rows), "rebuilt": len(ok), "G1": rate(g1) * len(ok) / max(len(rows), 1),
                      "G2_gm16": rate(g2_gm), "G2_das": rate(g2_das), "n_das_c32": len(g2_das)}
        gates[arm]["pass"] = bool(gates[arm]["G1"] >= GATE and gates[arm]["G2_gm16"] >= GATE and gates[arm]["G2_das"] >= GATE)
        sp = np.array([r["split"] for r in ok])
        x = np.array([gap(r, 120) for r in ok])
        h = S.paired_hypothesis(x[sp == "test"], x[sp == "valid"])
        if not gates[arm]["pass"]:
            h["verdict"] = f"DESCRIPTIVE (gate failed; {h['verdict']} if read)"
        H1[f"C51-H1 {arm} ({label}): log eps(matched) - log eps(DAS) > 0 at k = 120"] = h
        g20, g120 = np.array([gap(r, 20) for r in ok]), x
        boot = np.random.default_rng(0).integers(0, len(ok), (4000, len(ok)))
        rb = g120[boot].mean(1) / g20[boot].mean(1)
        d = {"label": label, "R": float(g120.mean() / g20.mean()), "R_ci": [float(np.quantile(rb, 0.025)), float(np.quantile(rb, 0.975))],
             "mean_gap": {k: float(np.mean([gap(r, k) for r in ok])) for k in STEPS}}
        for k in STEPS:
            e = {rt: [r["routes"][f"{rt}_k{k}"]["eps"] for r in ok] for rt in ("das", "gm16")}
            cheaper = sum(gap(r, k) < 0 for r in ok)
            dearer = sum(gap(r, k) > 0 for r in ok)
            d[f"k{k}"] = {"success_at_0.4": {rt: float(np.mean([v is not None and v <= 0.4 + 1e-9 for v in e[rt]])) for rt in e},
                          "success_grid": {rt: float(np.mean([v is not None for v in e[rt]])) for rt in e},
                          "median_eps": {rt: float(np.median([v if v is not None else EPS_CENSOR for v in e[rt]])) for rt in e},
                          "matched_cheaper": cheaper, "matched_dearer": dearer,
                          "sign_p": float(binomtest(cheaper, cheaper + dearer).pvalue) if cheaper + dearer else None}
        d["improved_k20_to_k120"] = {rt: int(sum(le(r["routes"][f"{rt}_k120"]["eps"]) < le(r["routes"][f"{rt}_k20"]["eps"]) for r in ok))
                                     for rt in ("das", "gm16")}
        desc[arm] = d
    for h, ph in zip(H1.values(), S.holm([h["p"] if h.get("p") is not None else 1.0 for h in H1.values()])):
        h["p_holm"] = ph
        if not h["verdict"].startswith("DESCRIPTIVE"):
            h["verdict"] = S.verdict(ph, h["mean_test"], h["mean_valid"], h.get("p_reversed"))
    held = lambda h: h["verdict"] in ("STRONG", "SUPPORTED")
    hs, rs = list(H1.values()), [desc[a]["R"] for a in desc]
    if len(hs) < len(ARMS) or any(h["verdict"].startswith("DESCRIPTIVE") for h in hs):
        reading = "NO READING (an arm is missing or failed a gate; see gates)"
    elif not all(held(h) for h in hs):
        reading = "GAP CLOSES"
    elif all(r >= 0.5 for r in rs):
        reading = "GAP PERSISTS"
    else:
        reading = "GAP NARROWS"
    C.atomic_json(out / "summary.json", {"gates": gates, "hypotheses": H1, "descriptive": desc, "reading": reading})
    L = ["# C51 — DAS route vs matched-control route at 20/60/120 PGD steps (results)", "",
         "Registered.", "", f"**Pre-registered reading: {reading}**", "", "## Gates", ""]
    L += [f"- {arm}: {json.dumps(g)}" for arm, g in gates.items()]
    L += ["", "## C51-H1", "", S.HYP_HEADER] + [S.hyp_row(k, h) for k, h in H1.items()]
    L += ["", "## Retention and descriptive", ""]
    for arm, d in desc.items():
        L += [f"### {arm}: {d['label']}", "", f"- R = gap(k120) / gap(k20) = {d['R']:.3f} [{d['R_ci'][0]:.3f}, {d['R_ci'][1]:.3f}]; "
              f"mean log gap {json.dumps({k: round(v, 3) for k, v in d['mean_gap'].items()})}",
              f"- questions improved from k20 to k120: {json.dumps(d['improved_k20_to_k120'])}", "",
              "| k | success ≤ 0.4 (DAS / matched) | success in grid (DAS / matched) | median ε̂ (DAS / matched) | matched cheaper / dearer (sign p) |",
              "|---|---|---|---|---|"]
        for k in STEPS:
            v = d[f"k{k}"]
            L.append(f"| {k} | {v['success_at_0.4']['das']:.2f} / {v['success_at_0.4']['gm16']:.2f} | {v['success_grid']['das']:.2f} / "
                     f"{v['success_grid']['gm16']:.2f} | {v['median_eps']['das']:.2f} / {v['median_eps']['gm16']:.2f} | "
                     f"{v['matched_cheaper']} / {v['matched_dearer']} ({S.fmt_p(v['sign_p'])}) |")
        L.append("")
    (out / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else C.RESULTS / "search_effort")
