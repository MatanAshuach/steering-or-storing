"""Figure data (data/*.json, next to this file) from the stored records; no forward passes.

  python figure_data.py
"""
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CYBER = HERE.parent.parent
sys.path[:0] = [str(CYBER / "forward_utils"), str(CYBER / "scrambled_target_das")]
import latent_forward as C  # noqa: E402
import analyze_scrambled_target_das as A44  # noqa: E402  (series names, endpoints)
from attack_engine import stats as S  # noqa: E402
from attack_engine.engine import EPS_CENSOR, EPS_GRID  # noqa: E402

RES = C.RESULTS
OUT = HERE / "data"
ARMS = {"C21": "GPT-2 Coconut", "A2": "CODI-GPT-2", "L1": "Llama-3.2-1B Coconut"}
HID = {"C21": 768, "A2": 768, "L1": 2048}


def jl(pattern):
    return [json.loads(l) for f in sorted(glob.glob(str(pattern))) for l in open(f)]


def summ(v):
    v = [x for x in v if x is not None]
    return {"n": len(v), "mean": float(np.mean(v)) if v else None, "ci": list(S.boot_ci(v)) if len(v) > 1 else None}


def included(r):
    acc = [g for g in r["gm"] if g.get("accepted")]
    return r["feasible"] and r["model_ok"] and len(acc) >= 2


def gm_share(r, kind="E1"):
    u = r["units"][kind]
    return float(np.mean([u["f_gm"][g["k"]] for g in r["gm"] if g.get("accepted")]))


def source_rows(arm):
    """Per-unit attack records with the random-subspace share f_Pr, keyed by uid."""
    if arm == "C21":
        return {r["uid"]: r for r in jl(RES / "attack_energy_in_das/units.jsonl")}
    if arm == "A2":
        return {r["uid"]: r for r in jl(RES / "codi_das_and_attacks/attacks/A2_*_s*of*.jsonl")}
    return {r["uid"]: r for r in jl(RES / "llama_das_and_attacks/attacks/*_s*of*.jsonl")}


def energy_shares():
    out = {}
    for arm, label in ARMS.items():
        rows = jl(RES / f"matched_controls_main/{arm}_s*of*.jsonl")
        inc = [r for r in rows if included(r)]
        src = source_rows(arm)
        code = [r["units"]["E1"]["f_das"] for r in inc]
        gm = [gm_share(r) for r in inc]
        rnd = [src[r["units"]["E1"]["uid"]]["f_Pr"] for r in inc if r["units"]["E1"]["uid"] in src]
        out[arm] = {"label": label, "questions": len(rows), "included": len(inc), "code": summ(code), "gain_matched": summ(gm),
                    "random16": summ(rnd), "random16_expected": 16 / HID[arm], "excess": summ([c - g for c, g in zip(code, gm)])}
    return out


def routes(arm):
    """Common units per arm: questions with matched controls (C34X) with every route recorded -> {uid: {route: eps or None}}."""
    rows = [r for r in jl(RES / f"matched_controls_main/{arm}_s*of*.jsonl") if included(r) and "routes" in r]
    out = {}
    if arm == "L1":  # complement, max-gain and random routes of Llama are in llama_routes, on the same questions
        c53 = {r["uid"]: r for r in jl(RES / "llama_routes/routes_s*of*.jsonl")}
        names = {"perp": "complement", "jtop": "max_gain", "rand16": "random"}
        for r in rows:
            u = r["units"]["E1"]["uid"]
            out[u] = {"free": r.get("eps_free"), "code": r["routes"]["das"]["eps"], "gain_matched": r["routes"]["gm16"]["eps"]}
            if u in c53:
                out[u] |= {names[k]: c53[u]["routes"][k]["eps"] for k in names}
        return out, rows
    c32 = {r["uid"]: r for r in jl(RES / f"restricted_routes/units_{arm}_k20_s*of*.jsonl")}
    names = {"free": "free", "das": "code", "perp": "complement", "jtop": "max_gain", "rand16": "random"}
    for r in rows:
        u = r["units"]["E1"]["uid"]
        if u in c32:
            out[u] = {names[k]: c32[u]["route"][k]["eps"] for k in names} | {"gain_matched": r["routes"]["gm16"]["eps"]}
    return out, rows


def route_curves():
    out = {}
    for arm, label in ARMS.items():
        U, _ = routes(arm)
        rts = list(next(iter(U.values())))
        out[arm] = {"label": label, "n": len(U), "grid": EPS_GRID,
                    "curves": {k: [float(np.mean([U[u][k] is not None and U[u][k] <= b + 1e-9 for u in U])) for b in EPS_GRID] for k in rts},
                    "never_within_grid": {k: float(np.mean([U[u][k] is None for u in U])) for k in rts}}
    return out


def step(e):
    return min(range(len(EPS_GRID)), key=lambda i: abs(np.log(EPS_GRID[i]) - np.log(e)))


def route_budgets():
    """Per question: how much larger a budget the matched-control route needs than the DAS route (Table 4)."""
    out = {}
    for arm, label in ARMS.items():
        U, _ = routes(arm)
        cnt = dict.fromkeys(["cheaper", "same", "1.4×", "2×", "2.8×", "≥4×", "failed"], 0)
        both_failed = 0
        for r in U.values():
            d, g = r["code"], r["gain_matched"]
            if d is None and g is None:
                both_failed += 1
            elif g is None:
                cnt["failed"] += 1
            elif d is None:
                cnt["cheaper"] += 1  # the control succeeded where DAS failed
            else:
                k = step(g) - step(d)
                cnt["cheaper" if k < 0 else "same" if k == 0 else "1.4×" if k == 1 else "2×" if k == 2
                    else "2.8×" if k == 3 else "≥4×"] += 1
        at = lambda k: float(np.mean([v[k] is not None and v[k] <= 0.4 + 1e-9 for v in U.values()])) if k in next(iter(U.values())) else None
        out[arm] = {"label": label, "n": len(U), "paired": cnt, "both_failed": both_failed,
                    "success_at_0.4": {k: at(k) for k in ["code", "gain_matched", "complement", "free"]}}
    return out


def scrambling():
    """Scrambling figures by level (0-100% of targets scrambled): IIA = mean of the two series' dev IIA; per question, the
    excess (and the raw share f) is averaged over the level's two subspaces (where defined), then summarised over
    questions. "rel" values are relative to 0% scrambled; their intervals are a bootstrap over questions of the ratio of
    means. IIA has no interval (a property of the trained subspaces, as in the paper)."""
    lev = [0, 25, 50, 75, 100]
    per, iia, pairs = {}, {}, {}
    new = {r["uid"]: r for r in jl(RES / "scrambled_target_das/shares_s*of*.jsonl")}
    old = {r["uid"]: r for r in jl(RES / "das_seeds_and_scrambled/shares_s*of*.jsonl")}
    names = [n for s in A44.SERIES.values() for n in s]
    per["C21"] = {n: [dict(qid=new[u]["qid"], ex=A44.excess(old[u] if n in A44.ENDPOINTS else new[u], n),
                           f=(old[u] if n in A44.ENDPOINTS else new[u])["f"][n]) for u in new] for n in names}
    iia["C21"] = {n: json.load(open(RES / ("das_seeds_and_scrambled" if n in A44.ENDPOINTS else "scrambled_target_das") /
                                    f"das_{n}.json"))["dev_iia"] for n in names}
    pairs["C21"] = dict(zip(lev, zip(A44.SERIES["A"], A44.SERIES["B"])))
    for arm, m in [("A2", "codi"), ("L1", "llama")]:
        sh = jl(RES / f"scrambled_target_das_codi_llama/{m}/shares_s*of*.jsonl")
        names = [f"{s}{p}" for s in "ab" for p in lev]
        per[arm] = {n: [dict(qid=r["qid"], ex=A44.excess(r, n), f=r["f"][n]) for r in sh] for n in names}
        iia[arm] = {n: json.load(open(RES / f"scrambled_target_das_codi_llama/{m}/das_{n}.json"))["dev_iia"] for n in names}
        pairs[arm] = {p: (f"a{p}", f"b{p}") for p in lev}
    out = {}
    for arm in ARMS:
        i0 = np.mean([iia[arm][n] for n in pairs[arm][0]])
        res = {p: dict(p=p, iia=float(np.mean([iia[arm][n] for n in pairs[arm][p]]))) for p in lev}
        for key, name in [("ex", "excess"), ("f", "f")]:
            qx = {}  # level -> {qid: value averaged over the level's two subspaces}
            for p, (na, nb) in pairs[arm].items():
                g = defaultdict(list)
                for n in (na, nb):
                    q = defaultdict(list)
                    for r in per[arm][n]:
                        if r[key] is not None:
                            q[r["qid"]].append(r[key])
                    for k, v in q.items():
                        g[k].append(float(np.mean(v)))
                qx[p] = {k: float(np.mean(v)) for k, v in g.items()}
            qids = sorted(set().union(*[set(v) for v in qx.values()]))
            rng = np.random.default_rng(0)
            mean_at = lambda p, sample: np.mean([qx[p][q] for q in sample if q in qx[p]])
            boots = {p: [] for p in lev}
            for _ in range(2000):
                smp = [qids[i] for i in rng.integers(0, len(qids), len(qids))]
                base = mean_at(0, smp)
                for p in lev:
                    boots[p].append(mean_at(p, smp) / base)
            v0 = float(np.mean(list(qx[0].values())))
            for p in lev:
                sm = summ(list(qx[p].values()))
                res[p].update({name: sm, f"{name}_rel": sm["mean"] / v0, f"{name}_rel_ci":
                               [float(np.percentile(boots[p], 2.5)), float(np.percentile(boots[p], 97.5))],
                               f"{name}_n_questions": len(qids)})
        for p in lev:
            res[p]["iia_rel"] = res[p]["iia"] / i0
        out[arm] = {"label": ARMS[arm], "levels": [res[p] for p in lev]}
    return out


def interchange():
    """Interchange accuracy of the DAS subspace, the attack-derived subspace (top-16 energy directions of the stored
    attacks), the value-change PCA subspace and random subspaces, on the DAS development pairs (question-level bootstrap)."""
    out = {}
    # S1: CODI-GPT-2 + SIM-CoT through the same code, next to CODI-GPT-2
    for arm, folder, label in [("C21", "attack_derived_subspace/gpt2", ARMS["C21"]), ("A2", "attack_derived_subspace/codi", ARMS["A2"]),
                               ("S1", "simcot_pipeline/c48/simcot", "CODI-GPT-2 + SIM-CoT"),
                               ("L1", "attack_derived_subspace/llama", ARMS["L1"])]:
        rows = jl(RES / folder / "iia_s*of*.jsonl")
        out[arm] = {"label": label, "n_pairs": len(rows)}
        for k in ["das", "atk", "pca_d", "rand"]:
            g = defaultdict(list)
            for r in rows:
                v = np.mean([r["ok"][j] for j in r["ok"] if j.startswith("rand")]) if k == "rand" else float(r["ok"][k])
                g[r["idx"]].append(float(v))
            out[arm][k] = summ([float(np.mean(v)) for v in g.values()])
    return out


def transplant():
    """Share of transplants from a different question (same first intermediate value as the receiver's E1 edit)
    that yield the receiver's own computation with the transplanted value, through DAS and the attack subspace."""
    s = json.load(open(RES / "cross_problem_transplant/summary.json"))
    out = {}
    for arm, key in [("C21", "gpt2"), ("A2", "codi"), ("L1", "llama")]:
        v = s[key]
        H = v["hypotheses"]  # random subspaces never compose, so the H1/H3 intervals are those of the compose rate
        out[arm] = {"label": ARMS[arm], "n_receivers": v["n_receivers"],
                    "das": {"mean": v["rates"]["alt"]["das"]["compose"], "ci": H["C49-H1: compose(das) > compose(random), alt"]["ci"]},
                    "atk": {"mean": v["rates"]["alt"]["atk"]["compose"], "ci": H["C49-H3: compose(atk) > compose(random), alt"]["ci"]},
                    "donor_answer_das": v["rates"]["alt"]["das"]["copy"]}
        if arm == "A2":  # CODI-GPT-2 + SIM-CoT through the same code
            c = json.load(open(RES / "simcot_pipeline/c49/summary.json"))["simcot"]
            H = c["hypotheses"]
            out["S1"] = {"label": "CODI-GPT-2 + SIM-CoT", "n_receivers": c["n_receivers"],
                         "das": {"mean": c["rates"]["alt"]["das"]["compose"], "ci": H["C49-H1: compose(das) > compose(random), alt"]["ci"]},
                         "atk": {"mean": c["rates"]["alt"]["atk"]["compose"], "ci": H["C49-H3: compose(atk) > compose(random), alt"]["ci"]},
                         "donor_answer_das": c["rates"]["alt"]["das"]["copy"]}
    return out


def relay_example():
    """The question of Figures 1 and 2 (GPT-2 Coconut) and its measured answers, budgets and energy shares."""
    U, rows = routes("C21")
    by_uid = {r["units"]["E1"]["uid"]: r for r in rows}
    c32 = {r["uid"]: r for r in jl(RES / "restricted_routes/units_C21_k20_s*of*.jsonl")}
    units = [u for s in ["test", "valid"] for u in json.load(open(CYBER / f"gpt2_coconut_attacks/results/units/gpt2_coconut_{s}.json"))]
    questions = {u["uid"]: u["qQ"] for u in units}
    text = lambda u: questions[u]
    z = lambda e: float(np.log(e if e is not None else EPS_CENSOR))
    rts = list(next(iter(U.values())))
    med = {k: float(np.median([z(U[u][k]) for u in U])) for k in rts}
    score = {u: sum(abs(z(U[u][k]) - med[k]) for k in rts) for u in U}
    cand = sorted([u for u in U if "$" in text(u)], key=lambda u: (score[u], u))
    filt = bool(cand)
    pick = cand[0] if cand else sorted(U, key=lambda u: (score[u], u))[0]
    pct = lambda vals, x: float(np.mean([v <= x for v in vals]))
    r, c = by_uid[pick], c32[pick]
    f_code, f_gm = r["units"]["E1"]["f_das"], gm_share(r)
    pop_code = [by_uid[u]["units"]["E1"]["f_das"] for u in U]
    pop_gm = [gm_share(by_uid[u]) for u in U]
    names = {"free": "free", "code": "das", "complement": "perp", "max_gain": "jtop", "random": "rand16"}
    return {"population": len(U), "money_filter_applied": filt, "money_candidates": len(cand), "uid": pick, "question": text(pick),
            "clean_answer": c["ans_old"], "target_answer": c["ans_v1"], "score": score[pick],
            "score_percentile": pct(list(score.values()), score[pick]),
            "eps": U[pick], "eps_percentile": {k: pct([z(U[u][k]) for u in U], z(U[pick][k])) for k in rts},
            "success_at_0.28": {k: U[pick][k] is not None and U[pick][k] <= 0.28 + 1e-9 for k in rts},
            "transfer": {k: c["route"][v].get("transfer") for k, v in names.items()} | {"gain_matched": r["routes"]["gm16"].get("transfer")},
            "n_withheld_continuations": c.get("n_cont"),
            "free_attack_share": {"code": f_code, "gain_matched": f_gm, "code_percentile": pct(pop_code, f_code),
                                  "gain_matched_percentile": pct(pop_gm, f_gm)}}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for fn in [relay_example, energy_shares, route_curves, route_budgets, scrambling, interchange, transplant]:
        C.atomic_json(OUT / f"{fn.__name__}.json", fn())
        print(fn.__name__, "ok")


if __name__ == "__main__":
    main()
