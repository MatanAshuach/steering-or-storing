"""Registered analysis of the Llama restricted routes and search-effort check.

  python analyze_llama_routes.py [<results dir>]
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
from attack_engine.engine import EPS_CENSOR, EPS_GRID  # noqa: E402

STEPS = [20, 60, 120]
GATE = 0.90


def jl(pattern):
    return [json.loads(l) for f in sorted(glob.glob(str(pattern))) for l in open(f)]


def le(e):
    return float(np.log(e if e is not None else EPS_CENSOR))


def grid_step(e):
    return len(EPS_GRID) if e is None else min(range(len(EPS_GRID)), key=lambda i: abs(np.log(EPS_GRID[i]) - np.log(e)))


def boot_mean(x, seed=0):
    x = np.asarray(x, float)
    b = x[np.random.default_rng(seed).integers(0, len(x), (4000, len(x)))].mean(1)
    return [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


def by_split(rows, fn):
    sp = np.array([r["split"] for r in rows])
    x = np.array([fn(r) for r in rows])
    return S.paired_hypothesis(x[sp == "test"], x[sp == "valid"])


def part_a(out):
    rows = jl(out / "routes_s*of*.jsonl")
    if not rows:
        return None, {}, []
    eps = {r["qid"]: {"free": r["stored"]["free"], "das": r["stored"]["das"], "gm16": r["stored"]["gm16"],
                      **{k: v["eps"] for k, v in r["routes"].items()}} for r in rows}
    H = {"C53-H1 (Llama): log eps(rand16) - log eps(das) > 0": by_split(rows, lambda r: le(eps[r["qid"]]["rand16"]) - le(eps[r["qid"]]["das"])),
         "C53-H2 (Llama): log eps(jtop) - log eps(das) > 0": by_split(rows, lambda r: le(eps[r["qid"]]["jtop"]) - le(eps[r["qid"]]["das"]))}
    for h, ph in zip(H.values(), S.holm([h["p"] for h in H.values()])):
        h["p_holm"] = ph
        h["verdict"] = S.verdict(ph, h["mean_test"], h["mean_valid"], h.get("p_reversed"))
    E = list(eps.values())
    routes = ["free", "perp", "das", "jtop", "gm16", "rand16"]
    d = {"n": len(E), "routes": {rt: {"success_grid": float(np.mean([e[rt] is not None for e in E])),
                                      "success_at_0.4": float(np.mean([e[rt] is not None and e[rt] <= 0.4 + 1e-9 for e in E])),
                                      "median_eps": float(np.median([e[rt] if e[rt] is not None else EPS_CENSOR for e in E]))}
                                 for rt in routes},
         "curves": {rt: [float(np.mean([e[rt] is not None and e[rt] <= b + 1e-9 for e in E])) for b in EPS_GRID] for rt in routes},
         "grid": EPS_GRID,
         "jtop_code_overlap": float(np.mean([r["jtop_code_overlap"] for r in rows]))}
    pf = [le(e["perp"]) - le(e["free"]) for e in E]
    d["log_perp_minus_free"] = {"mean": float(np.mean(pf)), "ci": boot_mean(pf)}
    d["perp_median_steps_above_free"] = int(grid_step(np.median([e["perp"] if e["perp"] is not None else EPS_CENSOR for e in E]))
                                            - grid_step(np.median([e["free"] if e["free"] is not None else EPS_CENSOR for e in E])))
    not_needed = d["routes"]["perp"]["success_grid"] >= 0.90 and d["perp_median_steps_above_free"] <= 1
    held = lambda h: h["verdict"] in ("STRONG", "SUPPORTED")
    hs = list(H.values())
    reading = [("NOT NECESSARY (as in the other two models)" if not_needed else "EXCLUDING THE DAS SUBSPACE COSTS MORE IN LLAMA"),
               "ordering extends to Llama (H1)" if held(hs[0]) else f"H1 {hs[0]['verdict']}",
               "max-gain not cheaper (H2)" if held(hs[1]) else f"H2 {hs[1]['verdict']}: max-gain as cheap or cheaper in Llama"]
    return H, d, reading


def part_b(out):
    rows = jl(out / "effort_s*of*.jsonl")
    if not rows:
        return None, {}, {}, None
    ok = [r for r in rows if r["rebuilt"]]
    gap = lambda r, k: le(r["routes"][f"gm16_k{k}"]["eps"]) - le(r["routes"][f"das_k{k}"]["eps"])
    g1 = [abs(r["code_err"] - r["stored"]["code_err"]) <= 1e-6 and abs(r["err_max"] - r["stored"]["err_max"]) <= 0.02 for r in ok]
    rate = lambda v: float(np.mean(v)) if v else 0.0
    gates = {"questions": len(rows), "rebuilt": len(ok), "G1": rate(g1) * len(ok) / max(len(rows), 1),
             "G2_gm16": rate([r["routes"]["gm16_k20"]["eps"] == r["stored"]["gm16"] for r in ok]),
             "G2_das": rate([r["routes"]["das_k20"]["eps"] == r["stored"]["das"] for r in ok])}
    gates["pass"] = bool(gates["G1"] >= GATE and gates["G2_gm16"] >= GATE and gates["G2_das"] >= GATE)
    h = by_split(ok, lambda r: gap(r, 120))
    h["p_holm"] = h["p"]  # a single test in this family
    if not gates["pass"]:
        h["verdict"] = f"DESCRIPTIVE (gate failed; {h['verdict']} if read)"
    H = {"C53-H3 (Llama): log eps(matched) - log eps(DAS) > 0 at k = 120": h}
    g20, g120 = np.array([gap(r, 20) for r in ok]), np.array([gap(r, 120) for r in ok])
    boot = np.random.default_rng(0).integers(0, len(ok), (4000, len(ok)))
    rb = g120[boot].mean(1) / g20[boot].mean(1)
    d = {"R": float(g120.mean() / g20.mean()), "R_ci": [float(np.quantile(rb, 0.025)), float(np.quantile(rb, 0.975))],
         "mean_gap": {k: float(np.mean([gap(r, k) for r in ok])) for k in STEPS}}
    for k in STEPS:
        e = {rt: [r["routes"][f"{rt}_k{k}"]["eps"] for r in ok] for rt in ("das", "gm16")}
        cheaper, dearer = sum(gap(r, k) < 0 for r in ok), sum(gap(r, k) > 0 for r in ok)
        d[f"k{k}"] = {"success_at_0.4": {rt: float(np.mean([v is not None and v <= 0.4 + 1e-9 for v in e[rt]])) for rt in e},
                      "success_grid": {rt: float(np.mean([v is not None for v in e[rt]])) for rt in e},
                      "median_eps": {rt: float(np.median([v if v is not None else EPS_CENSOR for v in e[rt]])) for rt in e},
                      "matched_cheaper": cheaper, "matched_dearer": dearer,
                      "sign_p": float(binomtest(cheaper, cheaper + dearer).pvalue) if cheaper + dearer else None}
    d["improved_k20_to_k120"] = {rt: int(sum(le(r["routes"][f"{rt}_k120"]["eps"]) < le(r["routes"][f"{rt}_k20"]["eps"]) for r in ok))
                                 for rt in ("das", "gm16")}
    if h["verdict"].startswith("DESCRIPTIVE"):
        reading = "NO READING (a gate failed; see gates)"
    elif h["verdict"] not in ("STRONG", "SUPPORTED"):
        reading = "GAP CLOSES"
    else:
        reading = "GAP PERSISTS" if d["R"] >= 0.5 else "GAP NARROWS"
    return H, d, gates, reading


def main(out):
    out = Path(out)
    HA, dA, rA = part_a(out)
    HB, dB, gB, rB = part_b(out)
    C.atomic_json(out / "summary.json", {"part_a": {"hypotheses": HA, "descriptive": dA, "reading": rA},
                                         "part_b": {"hypotheses": HB, "descriptive": dB, "gates": gB, "reading": rB}})
    L = ["# C53 — Llama: restricted routes (Part A) and search effort (Part B) (results)", "",
         "Registered. Llama-3.2-1B Coconut, thought 1, Figure 4's 42 questions.", ""]
    if HA:
        L += ["## Part A — routes at 20 steps per budget", "", f"**Pre-registered reading: {'; '.join(rA)}**", "",
              S.HYP_HEADER] + [S.hyp_row(k, h) for k, h in HA.items()]
        L += ["", "| route | success in grid | success at ε = 0.4 | median ε̂ (failure = 2.26) |", "|---|---|---|---|"]
        L += [f"| {rt} | {v['success_grid']:.2f} | {v['success_at_0.4']:.2f} | {v['median_eps']:.2f} |" for rt, v in dA["routes"].items()]
        L += ["", f"- log ε̂(perp) − log ε̂(free): {dA['log_perp_minus_free']['mean']:+.3f} "
              f"[{dA['log_perp_minus_free']['ci'][0]:+.3f}, {dA['log_perp_minus_free']['ci'][1]:+.3f}]; "
              f"median perp is {dA['perp_median_steps_above_free']} grid step(s) above free",
              f"- overlap of jtop with the DAS subspace: {dA['jtop_code_overlap']:.3f}", ""]
    if HB:
        L += ["## Part B — DAS vs matched route at 20 / 60 / 120 steps", "", f"**Pre-registered reading: {rB}**", "",
              f"- gates: {json.dumps(gB)}", "", S.HYP_HEADER] + [S.hyp_row(k, h) for k, h in HB.items()]
        L += ["", f"- R = gap(k120) / gap(k20) = {dB['R']:.3f} [{dB['R_ci'][0]:.3f}, {dB['R_ci'][1]:.3f}]; mean log gap "
              f"{json.dumps({k: round(v, 3) for k, v in dB['mean_gap'].items()})}",
              f"- questions improved from k20 to k120: {json.dumps(dB['improved_k20_to_k120'])}", "",
              "| k | success ≤ 0.4 (DAS / matched) | success in grid (DAS / matched) | median ε̂ (DAS / matched) | matched cheaper / dearer (sign p) |",
              "|---|---|---|---|---|"]
        for k in STEPS:
            v = dB[f"k{k}"]
            L.append(f"| {k} | {v['success_at_0.4']['das']:.2f} / {v['success_at_0.4']['gm16']:.2f} | {v['success_grid']['das']:.2f} / "
                     f"{v['success_grid']['gm16']:.2f} | {v['median_eps']['das']:.2f} / {v['median_eps']['gm16']:.2f} | "
                     f"{v['matched_cheaper']} / {v['matched_dearer']} ({S.fmt_p(v['sign_p'])}) |")
    (out / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else C.RESULTS / "llama_routes")
