"""Registered analysis of the extra-seed and fully scrambled DAS subspaces (GPT-2 Coconut).

  python analyze_das_seeds_and_scrambled.py [<results dir>]   # writes summary.json, RESULTS.md
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "forward_utils"))
import latent_forward as C  # noqa: E402
from attack_engine import stats as S  # noqa: E402

NAMES = ["orig", "seed23", "seed24", "scram", "scram2"]
TRAINED = NAMES[1:]


def jl(pattern):
    return [json.loads(l) for f in sorted(glob.glob(str(pattern))) for l in open(f)]


def split(rows, fn):
    """Paired differences per split (None dropped)."""
    out = {"test": [], "valid": []}
    for r in rows:
        v = fn(r)
        if v is not None:
            out[r["split"]].append(v)
    return out


def excess(r, k):
    c = (r.get("gm") or {}).get(k)
    if not c or not c["feasible"] or not c["model_ok"] or len(c["shares"]) < 2:
        return None
    return r["f"][k] - float(np.mean(c["shares"]))


def mean_ci(v):
    v = [x for x in v if x is not None]
    return {"n": len(v), "mean": float(np.mean(v)), "median": float(np.median(v)), "ci": S.boot_ci(v)} if v else {"n": 0}


def gates(out):
    sys.path.insert(0, str(HERE))
    import run_das_seeds_and_scrambled as R40  # only for the train/dev split (no model is loaded)
    g = {}
    info = {n: json.load(open(out / f"das_{n}.json")) for n in TRAINED}
    g["orth_err_max"] = max(i["orth_err"] for i in info.values())
    g["G_orthonormal"] = g["orth_err_max"] < 1e-5
    for n in ["scram", "scram2"]:
        m = json.load(open(out / f"scramble_{n}.json"))
        g[f"{n}_fixed_points"] = sum(e["idx"] == e["scram_from"] for e in m)
        g[f"{n}_same_answer"] = sum(e["ans_true"] == e["ans_assigned"] for e in m)
        g[f"{n}_is_permutation"] = sorted(e["scram_from"] for e in m) == sorted(e["idx"] for e in m)
    g["G_scramble"] = all(g[f"{n}_fixed_points"] == 0 and g[f"{n}_same_answer"] == 0 and g[f"{n}_is_permutation"]
                          for n in ["scram", "scram2"])
    tr, dev = R40.split_pairs(R40.train_pairs())
    g["G_dev_disjoint"] = not ({p["idx"] for p in tr} & {p["idx"] for p in dev})
    v21 = json.load(open(C.RESULTS / "attack_energy_in_das/validity.json"))
    g["G_c1_reproduces"] = bool(v21["gates"]["G3_delta_reproduces_target"])
    g["passed"] = all(g[k] for k in ["G_orthonormal", "G_scramble", "G_dev_disjoint", "G_c1_reproduces"])
    return g, info


def main(out):
    out = Path(out)
    rows = jl(out / "shares_s*of*.jsonl")
    g, info = gates(out)
    H = {
        "C40-H1 seed23: f(seed23) > f(GM of seed23)": split(rows, lambda r: excess(r, "seed23")),
        "C40-H1 seed24: f(seed24) > f(GM of seed24)": split(rows, lambda r: excess(r, "seed24")),
        "C40-H2 a: f(seed23) > f(scram)": split(rows, lambda r: r["f"]["seed23"] - r["f"]["scram"]),
        "C40-H2 b: f(orig) > f(scram)": split(rows, lambda r: r["f"]["orig"] - r["f"]["scram"]),
    }
    H = {k: S.paired_hypothesis(v["test"], v["valid"]) for k, v in H.items()}
    for k, p in zip(H, S.holm([h["p"] for h in H.values()])):
        H[k]["p_holm"] = p
    desc = {
        "iia": {n: info[n]["dev_iia"] for n in TRAINED},
        "f_E1": {k: mean_ci([r["f"][k] for r in rows]) for k in NAMES},
        "f_E2": {k: mean_ci([r["f_E2"][k] for r in rows if "f_E2" in r]) for k in NAMES},
        "overlap_with_orig": {k: float(np.mean([r["overlap"][k] for r in rows])) for k in TRAINED} if rows else {},
        "excess_over_own_gm": {k: mean_ci([excess(r, k) for r in rows]) for k in NAMES},
        "gm_included_units": {k: sum(excess(r, k) is not None for r in rows) for k in NAMES},
        "gm_units_attempted": sum("gm" in r for r in rows),
        "scram2_paired": {"f(seed23) - f(scram2)": mean_ci([r["f"]["seed23"] - r["f"]["scram2"] for r in rows]),
                          "f(orig) - f(scram2)": mean_ci([r["f"]["orig"] - r["f"]["scram2"] for r in rows])},
        "seed_vs_orig": {k: mean_ci([r["f"][k] - r["f"]["orig"] for r in rows]) for k in ["seed23", "seed24"]},
    }
    C.atomic_json(out / "summary.json", {"n_units": len(rows), "gates": g, "hypotheses": H, "descriptive": desc})
    f = lambda x: "—" if x is None else f"{x:.3g}"
    ci = lambda h: f"[{f(h['ci'][0])}, {f(h['ci'][1])}]" if h.get("ci") else ""
    L = ["# C40 — extra-seed and scrambled-value DAS controls (results)", "",
         f"Pre-registered. E1 units: {len(rows)}. "
         f"Validity gates passed: **{g['passed']}**.", "",
         "```", json.dumps(g, indent=1), "```", "", "## Confirmatory (Holm over the four)", "", S.HYP_HEADER]
    L += [S.hyp_row(k, h) for k, h in H.items()]
    L += ["", "## Descriptive", "", "| subspace | dev IIA | mean f(E1) [CI] | mean f(E2) | overlap with orig | "
          "excess over own GM [CI] (n) |", "|---|---|---|---|---|---|"]
    for k in NAMES:
        e, fe = desc["excess_over_own_gm"][k], desc["f_E1"][k]
        L.append(f"| {k} | {f(desc['iia'][k]) if k in desc['iia'] else '0.82 (Exp 22)'} | "
                 f"{f(fe.get('mean'))} {ci(fe)} | {f(desc['f_E2'][k].get('mean'))} | "
                 f"{f(desc['overlap_with_orig'].get(k, 1.0))} | {f(e.get('mean'))} {ci(e)} ({e['n']}) |")
    L += ["", "Paired against scram2 (descriptive): " + "; ".join(f"{k} {f(v.get('mean'))} {ci(v)}" for k, v in desc["scram2_paired"].items()),
          "", "Seeds minus original (descriptive): " + "; ".join(f"{k} {f(v.get('mean'))} {ci(v)}" for k, v in desc["seed_vs_orig"].items()),
          "", f"Gain-matched units attempted: {desc['gm_units_attempted']}; included per subspace: {desc['gm_included_units']}.", "",
          "Reading note (pre-stated): the scrambled subspaces reached dev IIA 0.31 / 0.18 on the true value "
          "and share ≈ 0.38 of the original code, so they are not value-free. H2 is therefore a conservative contrast: a pass "
          "is informative; a failure is ambiguous rather than a refutation.", ""]
    (out / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else C.RESULTS / "das_seeds_and_scrambled")
