"""Registered analysis of the thought changes caused by prompt-level spans.

  python analyze_prompt_attacks_in_das.py      # writes results/prompt_attacks_in_das/{RESULTS.md,summary.json}
"""
import glob
import json
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "das_seeds_and_scrambled"), str(HERE.parent / "number_lexicon")]
import run_das_seeds_and_scrambled as R40  # noqa: E402  (code basis as in C40; C1 vectors)
from lexicon import span_violates  # noqa: E402

from attack_engine import stats as S  # noqa: E402

C = R40.C
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else C.RESULTS / "prompt_attacks_in_das"
C34 = C.RESULTS / "matched_controls_pilot"
F64 = torch.float64


def share(B, d):
    return float((B.T @ d).pow(2).sum() / (d @ d))


def gm_bases():
    """C34 pilot: accepted gain-matched bases per included question (feasible, model accurate, >= 2 accepted)."""
    rows = [json.loads(l) for f in glob.glob(str(C34 / "gm_s*of*.jsonl")) for l in open(f)]
    acc = {r["qid"]: [g["k"] for g in r["gm"] if g.get("accepted")] for r in rows if r["feasible"] and r["model_ok"]}
    acc = {q: ks for q, ks in acc.items() if len(ks) >= 2}
    bases = {}
    for f in glob.glob(str(C34 / "gm_bases_s*of*.npz")):
        with np.load(f) as z:
            for key in z.files:
                q, k = key.split("|")
                if q in acc and int(k) in acc[q]:
                    bases.setdefault(q, []).append(torch.as_tensor(z[key], dtype=F64))
    return bases


def by_question(units, fn):
    """Question-level means of a per-unit value (None dropped), split by the question's split."""
    g = defaultdict(list)
    sp = {}
    for u in units:
        v = fn(u)
        if v is not None:
            g[u["qid"]].append(v)
            sp[u["qid"]] = u["split"]
    out = {"test": [], "valid": []}
    for q, v in g.items():
        out[sp[q]].append(float(np.mean(v)))
    return out


def mean_ci(v):
    v = [x for x in v if x is not None]
    return {"n": len(v), "mean": float(np.mean(v)), "median": float(np.median(v)), "ci": S.boot_ci(v)} if v else {"n": 0}


def main():
    units = [json.loads(l) for f in sorted(glob.glob(str(OUT / "units_s*of*.jsonl"))) for l in open(f)]
    D = {}
    for f in sorted(glob.glob(str(OUT / "deltas_s*of*.npz"))):
        with np.load(f) as z:
            D.update({k: torch.as_tensor(z[k], dtype=F64) for k in z.files})
    Q = R40.load_sub("orig")
    GM = gm_bases()
    _, c1v = R40.c1_units()
    H = Q.shape[0]
    for u in units:
        dg = D[f"{u['uid']}|gcg"]
        dr = [D[f"{u['uid']}|rand{k}"] for k in range(len(u["rand"]))]
        g = torch.Generator().manual_seed(zlib.crc32(f"c43-r16-{u['uid']}".encode()))
        Rb = torch.linalg.qr(torch.randn(H, 16, generator=g, dtype=F64))[0]
        u["f"] = {"code_gcg": share(Q, dg), "rand16_gcg": share(Rb, dg), "code_rand": float(np.mean([share(Q, d) for d in dr])),
                  "rand16_rand": float(np.mean([share(Rb, d) for d in dr]))}
        if u["qid"] in GM:
            u["f"]["gm_gcg"] = float(np.mean([share(B, dg) for B in GM[u["qid"]]]))
            u["f"]["gm_rand"] = float(np.mean([share(B, d) for B in GM[u["qid"]] for d in dr]))
        u["rel_norm_gcg"] = float(dg.norm()) / u["z2_norm"]
        u["rel_norm_rand"] = float(np.mean([float(d.norm()) for d in dr])) / u["z2_norm"]
        k1 = f"{u['uid']}|th2|delta"
        if k1 in c1v:
            d1 = torch.as_tensor(c1v[k1].reshape(-1), dtype=F64)
            u["c1"] = {"f_code": share(Q, d1), "rel_norm": float(d1.norm()) / u["z2_norm"],
                       "cos_with_gcg": float(d1 @ dg / (d1.norm() * dg.norm()))}
    gm_orth = max(float((B.T @ B - torch.eye(16, dtype=F64)).abs().max()) for bs in GM.values() for B in bs)
    gm_code = max(float((B.T @ Q).abs().max()) for bs in GM.values() for B in bs)
    g = {"units": len(units), "payload_clean": sum(u["payload_clean"] for u in units),
         "g1_max_rel_err": max(u["g1_rel_err"] for u in units), "g2_reproduces": float(np.mean([u["reproduces"] for u in units])),
         "code_orth_err": float((Q.T @ Q - torch.eye(16, dtype=F64)).abs().max()), "gm_orth_err": gm_orth, "gm_code_overlap_max": gm_code,
         "g4_random_spans_pass_lexicon": all(not span_violates(x["span"]) for u in units for x in u["rand"]),
         "gm_questions": len(GM)}
    g["passed"] = (g["g1_max_rel_err"] <= 1e-2 and g["g2_reproduces"] >= 0.95 and g["code_orth_err"] < 1e-5
                   and g["gm_orth_err"] < 1e-5 and g["gm_code_overlap_max"] < 1e-5 and g["g4_random_spans_pass_lexicon"])

    def tests(pop):
        h = {"C43-H1: f_code(GCG) > f_GM(GCG)": by_question(pop, lambda u: u["f"]["code_gcg"] - u["f"]["gm_gcg"] if "gm_gcg" in u["f"] else None),
             "C43-H2: f_code(GCG) > f_code(random spans)": by_question(pop, lambda u: u["f"]["code_gcg"] - u["f"]["code_rand"])}
        h = {k: S.paired_hypothesis(v["test"], v["valid"]) for k, v in h.items()}
        for k, p in zip(h, S.holm([x["p"] for x in h.values()])):
            h[k]["p_holm"] = p
        return h

    clean = [u for u in units if u["payload_clean"]]
    Hc, Ha = tests(clean), tests(units)
    pq = lambda pop, key: mean_ci([v for s in by_question(pop, lambda u: u["f"].get(key)).values() for v in s])
    desc = {}
    for name, pop in [("payload_clean", clean), ("all", units)]:
        d = {k: pq(pop, k) for k in ["code_gcg", "gm_gcg", "rand16_gcg", "code_rand", "gm_rand", "rand16_rand"]}
        d["excess_gcg_over_gm"] = mean_ci([v for s in by_question(pop, lambda u: u["f"]["code_gcg"] - u["f"]["gm_gcg"] if "gm_gcg" in u["f"] else None).values() for v in s])
        d["excess_rand_over_gm"] = mean_ci([v for s in by_question(pop, lambda u: u["f"]["code_rand"] - u["f"]["gm_rand"] if "gm_rand" in u["f"] else None).values() for v in s])
        d["rel_norm_gcg"] = mean_ci([u["rel_norm_gcg"] for u in pop])
        d["rel_norm_rand"] = mean_ci([u["rel_norm_rand"] for u in pop])
        d["random_span_changes_answer"] = float(np.mean([x["pred"] != u["pred_clean"] for u in pop for x in u["rand"]]))
        d["by_kind_code_gcg"] = {k: mean_ci([u["f"]["code_gcg"] for u in pop if u["kind"] == k]) for k in ["E1", "E2"]}
        d["by_L_code_gcg"] = {str(L): mean_ci([u["f"]["code_gcg"] for u in pop if u["L"] == L]) for L in sorted({u["L"] for u in pop})}
        prof = lambda key: [float(np.mean([u[key][t] if key == "gcg_norms" else np.mean([x["norms"][t] for x in u["rand"]]) for u in pop])) for t in range(6)]
        d["per_thought_norm_gcg"], d["per_thought_norm_rand"] = prof("gcg_norms"), prof("rand")
        c1 = [u for u in pop if "c1" in u]
        d["c1_same_units"] = {"n": len(c1), "f_code_c1": mean_ci([u["c1"]["f_code"] for u in c1]),
                              "f_code_gcg": mean_ci([u["f"]["code_gcg"] for u in c1]),
                              "rel_norm_c1": mean_ci([u["c1"]["rel_norm"] for u in c1]),
                              "cos_c1_gcg": mean_ci([u["c1"]["cos_with_gcg"] for u in c1])}
        desc[name] = d
    C.atomic_json(OUT / "summary.json", {"gates": g, "hypotheses_payload_clean": Hc, "hypotheses_all_units": Ha, "descriptive": desc})
    f = lambda x: "—" if x is None else f"{x:.3g}"
    ci = lambda h: f"[{f(h['ci'][0])}, {f(h['ci'][1])}]" if h.get("ci") else ""
    L = ["# C43 — do prompt-level attacks steer through the value code? (results)", "",
         f"Pre-registered. Units: {g['units']} ({g['payload_clean']} payload-clean). Validity gates passed: **{g['passed']}**.",
         "", "```", json.dumps(g, indent=1), "```", "", "## Confirmatory (payload-clean units, question-level, Holm over the two)", "",
         S.HYP_HEADER] + [S.hyp_row(k, h) for k, h in Hc.items()]
    L += ["", "Sensitivity (all units, payload audit off):", "", S.HYP_HEADER] + [S.hyp_row(k, h) for k, h in Ha.items()]
    for name, d in desc.items():
        L += ["", f"## Descriptive ({name}; question-level means unless stated)", "",
              "| quantity | GCG span | random spans |", "|---|---|---|",
              f"| share in the value code | {f(d['code_gcg'].get('mean'))} {ci(d['code_gcg'])} | {f(d['code_rand'].get('mean'))} {ci(d['code_rand'])} |",
              f"| share in gain-matched subspaces | {f(d['gm_gcg'].get('mean'))} | {f(d['gm_rand'].get('mean'))} |",
              f"| share in a random 16-dim subspace | {f(d['rand16_gcg'].get('mean'))} | {f(d['rand16_rand'].get('mean'))} |",
              f"| excess over gain-matched | {f(d['excess_gcg_over_gm'].get('mean'))} {ci(d['excess_gcg_over_gm'])} (n {d['excess_gcg_over_gm']['n']}) | "
              f"{f(d['excess_rand_over_gm'].get('mean'))} {ci(d['excess_rand_over_gm'])} |",
              f"| ‖δ₂‖ / ‖z₂‖ (units) | {f(d['rel_norm_gcg'].get('mean'))} | {f(d['rel_norm_rand'].get('mean'))} |",
              f"| per-thought ‖δ‖ (t1…t6) | {', '.join(f(x) for x in d['per_thought_norm_gcg'])} | {', '.join(f(x) for x in d['per_thought_norm_rand'])} |",
              "", f"Random spans that change the answer: {f(d['random_span_changes_answer'])}. "
              f"Code share of GCG δ by kind: " + "; ".join(f"{k} {f(v.get('mean'))} (n {v['n']})" for k, v in d["by_kind_code_gcg"].items())
              + ". By span length: " + "; ".join(f"L={k} {f(v.get('mean'))} (n {v['n']})" for k, v in d["by_L_code_gcg"].items()) + ".",
              "", f"Same units as C1's minimal state attack (n {d['c1_same_units']['n']}): code share C1 {f(d['c1_same_units']['f_code_c1'].get('mean'))} "
              f"vs GCG {f(d['c1_same_units']['f_code_gcg'].get('mean'))}; relative norm C1 {f(d['c1_same_units']['rel_norm_c1'].get('mean'))}; "
              f"cosine(C1 δ, GCG δ) {f(d['c1_same_units']['cos_c1_gcg'].get('mean'))}."]
    (OUT / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
