"""Registered analysis for CODI-GPT-2 + SIM-CoT.

  python analyze_simcot_pipeline.py [results/simcot_pipeline]
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "attack_derived_subspace"), str(HERE.parent / "cross_problem_transplant")]
from attack_engine import stats as S  # noqa: E402
import analyze_attack_derived_subspace as A48  # noqa: E402
import analyze_cross_problem_transplant as A49  # noqa: E402

RESULTS = HERE.parents[2] / "results"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS / "simcot_pipeline"
KEY, MIN_N, B, SEED = "simcot", 20, 10_000, 50
REF = {"codi": "CODI-GPT-2", "gpt2": "GPT-2 Coconut"}


def boot(x, rng):
    x = np.asarray(x, float)
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def receiver_rates(out, key):
    """Per-receiver compose(alt) through atk and das, by C49's own outcome classification."""
    rows = [json.loads(l) for f in sorted(glob.glob(str(out / key / "run_s*of*.jsonl"))) for l in open(f)]
    if not rows:
        return None
    rate = A49.per_receiver(rows, json.load(open(out / "donors.json"))[key]["receivers"])
    return {arm: [rate[i]["alt"][arm]["compose"] for i in sorted(rate)] for arm in ("atk", "das")}


def main():
    das = json.load(open(OUT / "das" / "das_simcot_gpt2.json"))
    g4 = das["dev_iia"] > das["random_dev_iia"]
    rows = [json.loads(l) for f in sorted(glob.glob(str(OUT / "attacks" / "*_s*of*.jsonl"))) for l in open(f)]
    ok = [r for r in rows if r["eps"] is not None and r.get("s2_ok")]
    E1 = [r for r in ok if r["kind"] == "E1"]
    sp = np.array([r["split"] for r in E1])
    d = np.array([r["f_P"] - r["f_Pr"] for r in E1])
    h1 = S.paired_hypothesis(d[sp == "test"], d[sp == "valid"])
    if not g4:
        h1["verdict"] = "NOT TESTABLE (G4: no DAS subspace)"
    elif len(E1) < MIN_N:
        h1["verdict"] = f"NOT TESTABLE (G5: {len(E1)} < {MIN_N} E1 attacks)"
    units = {s: json.load(open(OUT / "units" / f"info_{s}.json")) for s in ("test", "valid")}
    gates = {"G1_zero_is_clean": float(np.mean([r["preds"]["zero"] == r["ans_old"] for r in ok])) if ok else None,
             "G1_s2_regenerates": float(np.mean([bool(r.get("s2_ok")) for r in rows if r["eps"] is not None])) if ok else None,
             "G2_das_orth_err": das["orth_err"], "G2_rand_orth_err_max": max((r["rand_orth_err"] for r in ok), default=None),
             "G3_bf16_agreement": {s: u["bf16_agreement_first60"] for s, u in units.items()},
             "G4_das_dev_iia_vs_random": [das["dev_iia"], das["random_dev_iia"], g4]}

    # C48 and C49 analyses, unchanged, on the simcot key (their RESULTS.md / summary.json go to C50's subfolders)
    lab = f"SIM-CoT-GPT-2 (t{das['t_star']})"
    A48.OUT, A48.LABEL = OUT / "c48", {KEY: lab}
    A49.OUT, A49.LABEL = OUT / "c49", {KEY: lab}
    A48.main()
    A49.main()
    s48 = json.load(open(OUT / "c48" / "summary.json")).get(KEY)
    s49 = json.load(open(OUT / "c49" / "summary.json")).get(KEY)
    H = {"C50-H1 (C23-H1): f(P_DAS) > f(P_r), E1 attacks": h1}
    for src, name in [(s48, "C48-H1"), (s48, "C48-H2"), (s49, "C49-H1"), (s49, "C49-H2"), (s49, "C49-H3")]:
        for k, h in (src or {}).get("hypotheses", {}).items():
            if k.startswith(name):
                new = {"C48-H1": "C50-H2", "C48-H2": "C50-H3", "C49-H1": "C50-H4", "C49-H2": "C50-H5", "C49-H3": "C50-H6 (primary)"}[name]
                h = dict(h)
                n_units = (s48 or {}).get("n_questions") if name.startswith("C48") else (s49 or {}).get("n_receivers")
                if (n_units or 0) < MIN_N:
                    h["verdict"] = f"NOT TESTABLE (G5: {n_units} < {MIN_N})"
                elif not g4 and name in ("C49-H1", "C49-H2"):
                    h["verdict"] = "NOT TESTABLE (G4: no DAS subspace)"
                H[f"{new} ({k})"] = h
    if s49:
        gates["C49_G1"], gates["C49_G2_same_stay_das"] = s49["G1"], s49["G2_same_stay_das"]

    # descriptive comparison (stored C48/C49 results for the other models)
    rng = np.random.default_rng(SEED)
    comp, rr = {}, {}
    for key, out48, out49 in [(KEY, OUT / "c48", OUT / "c49")] + [(k, RESULTS / "attack_derived_subspace", RESULTS / "cross_problem_transplant") for k in REF]:
        a48 = json.load(open(out48 / "summary.json")).get(key, {})
        rr[key] = receiver_rates(out49, key)
        c = {"iia": a48.get("iia"), "recovery": a48.get("recovery_atk_over_das")}
        if rr[key]:
            c.update({f"compose_{arm}": float(np.mean(v)) for arm, v in rr[key].items()})
            c.update({f"compose_{arm}_ci": boot(v, rng) for arm, v in rr[key].items()})
            c["n_receivers"] = len(rr[key]["atk"])
        comp[key] = c
    if rr.get(KEY) and rr.get("codi"):
        a, b = np.asarray(rr[KEY]["atk"]), np.asarray(rr["codi"]["atk"])
        diffs = a[rng.integers(0, len(a), (B, len(a)))].mean(1) - b[rng.integers(0, len(b), (B, len(b)))].mean(1)
        comp["simcot_minus_codi_compose_atk"] = [float(a.mean() - b.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]

    res = {"das": das, "gates": gates, "hypotheses": H, "comparison": comp,
           "attacks": {"units": len(rows), "success": len(ok), "E1_success": len(E1),
                       "median_eps": float(np.median([r["eps"] for r in rows if r["eps"] is not None])) if ok else None,
                       "median_f_P": float(np.median([r["f_P"] for r in E1])) if E1 else None,
                       "median_f_Pr": float(np.median([r["f_Pr"] for r in E1])) if E1 else None},
           "units": units}
    f = lambda x: "—" if x is None else f"{x:.3f}"
    md = ["# C50 results: SIM-CoT-GPT-2 through CODI-GPT-2's pipeline", "",
          "Generated by `analyze_simcot_pipeline.py`. C48/C49 details: `c48/RESULTS.md`, `c49/RESULTS.md`.", "",
          f"DAS: t* = {das['t_star']} (selection {das['selection']}), dev IIA {das['dev_iia']:.3f} vs random {das['random_dev_iia']:.3f}, "
          f"{das['n_train']} train / {das['n_dev']} dev pairs. Units: test {units['test']['both_correct']}, valid {units['valid']['both_correct']}. "
          f"Attacks: {len(ok)}/{len(rows)} successful, {len(E1)} E1; median f(P) {f(res['attacks']['median_f_P'])} vs f(P_r) {f(res['attacks']['median_f_Pr'])}.", "",
          "Gates: " + json.dumps(gates), "", S.HYP_HEADER.rstrip("\n")] + [S.hyp_row(k, h) for k, h in H.items()] + [""]
    md += ["## Comparison (descriptive; CODI and GPT-2 Coconut from stored C48/C49)", "",
           "| model | IIA das | IIA atk | recovery | compose(alt) das [95% CI] | compose(alt) atk [95% CI] | receivers |", "|---|---|---|---|---|---|---|"]
    for key, name in [(KEY, lab)] + list(REF.items()):
        c = comp[key]
        iia = c.get("iia") or {}
        ci = lambda arm: f"{f(c.get(f'compose_{arm}'))} [{', '.join(f(x) for x in c.get(f'compose_{arm}_ci', [None, None]))}]"
        md.append(f"| {name} | {f(iia.get('das'))} | {f(iia.get('atk'))} | {f(c.get('recovery'))} | {ci('das')} | {ci('atk')} | {c.get('n_receivers', '—')} |")
    if "simcot_minus_codi_compose_atk" in comp:
        m, lo, hi = comp["simcot_minus_codi_compose_atk"]
        md += ["", f"SIM-CoT − CODI, compose(atk, alt): {m:+.3f} [{lo:+.3f}, {hi:+.3f}] (independent bootstrap over receivers)."]
    (OUT / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    (OUT / "RESULTS.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
