"""Cross-problem transplants into GSM8K-Aug medication-dose questions.

  python run_medication_transplant.py items                                   (data only -> items.json, from candidates.json)
  python run_medication_transplant.py pilot  --model gpt2|codi|llama          (greedy readout of both versions)
  python run_medication_transplant.py donors                                  (both-correct receivers + C49 donors -> donors.json)
  python run_medication_transplant.py run    --model gpt2|codi|llama          (C49's loop, unchanged)
  python run_medication_transplant.py analyze                                 (RESULTS.md, summary.json, figure_example.json)
Env: C57_OUT, C47_DEVICE. C49's donor rules / pool, models, Item, C48 bases and outcome code are imported unchanged.
"""
import argparse
import json
import os
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cross_problem_transplant"))
import run_cross_problem_transplant as R49  # noqa: E402
import analyze_cross_problem_transplant as A49  # noqa: E402

R48, R47, R40, R, C, D = R49.R48, R49.R47, R49.R40, R49.R, R49.C, R49.D
OUT = Path(os.environ.get("C57_OUT", C.RESULTS / "medication_transplant"))
K, ARMS = R49.K, R49.ARMS
MODELS = ["gpt2", "codi", "llama"]
MEDW = re.compile(r"\b(medicines?|medications?|pills?|tablets?|capsules?|doses?|dosage|syrup|vaccines?|vaccinat\w*|"
                  r"injections?|drugs?|prescri\w*|antibiotics?|insulin|ibuprofen|aspirin|advil|tylenol|allegra|"
                  r"acetaminophen|vitamins?|multivitamins?|multi-vitamin|supplements?)\b", re.I)
EXCL = re.compile(r"time capsule|detergent|manufactur|pharmaceutical company|produce|population|algae|\$", re.I)
ASK = re.compile(r"\b(mg|milligrams?|grams?|pills?|tablets?|doses?|vitamins?|multivitamins?|capsules?|ml|milliliters?|caps)\b",
                 re.I)
CH = re.compile(r"\b(child|children|toddler|kid|baby|infant|young)\b", re.I)


def last_sentence(q):
    return re.split(r"(?<=[.?!])\s+", q.strip())[-1]


def cmd_items(a):
    rows = []
    for c in json.load(open(HERE / "candidates.json")):
        q = c["question"]
        if MEDW.search(q) and not EXCL.search(q) and ASK.search(last_sentence(q)):
            e = c["E1"]
            rows.append(dict(idx=c["idx"], qQ=q, qE=e["question"], ans_old=e["old_answer"], ans_new=e["new_answer"],
                             v_old=e["old_results"][0], v_new=e["new_results"][0], old_num=e["old_num"],
                             new_num=e["new_num"], steps=c["steps"], new_steps=e["new_steps"],
                             step2=c["steps"][1] if len(c["steps"]) > 1 else None, child=bool(CH.search(q))))
    if (HERE / "items.json").exists() and not a.force:
        sys.exit("items.json exists (fixed before any model run)")
    json.dump(dict(n=len(rows), n_child=sum(r["child"] for r in rows), items=rows), open(HERE / "items.json", "w"), indent=1)
    print(len(rows), "items;", sum(r["child"] for r in rows), "child")


def items():
    return json.load(open(HERE / "items.json"))["items"]


def cmd_pilot(a):
    out = OUT / a.model
    out.mkdir(parents=True, exist_ok=True)
    M = R47.model(a.model)
    its = items()[: a.limit]
    with open(out / "pilot.jsonl", "w") as f, torch.no_grad():
        for n, it in enumerate(its):
            pQ = R.Item(M, it["qQ"]).generate({})[0]
            pE = R.Item(M, it["qE"]).generate({})[0]
            f.write(json.dumps(dict(idx=it["idx"], predQ=pQ, predE=pE, okQ=pQ == it["ans_old"],
                                    okE=pE == it["ans_new"])) + "\n")
            f.flush()
    C.log(OUT, f"{a.model} pilot done: {len(its)}")


def build(key, its, recs, data):
    """C49's build_donors, with receivers = this model's both-correct medication items (pool and rules unchanged)."""
    pool = {}
    for p in R49.all_pairs(key):
        ed = recs[p["idx"]]["edits"]["E1"]
        for side, q, v, ans, st in [("Q", p["qQ"], ed["old_results"][0], ed["old_answer"], data[p["idx"]]["steps"][0]),
                                    ("E", p["qE"], ed["new_results"][0], ed["new_answer"], ed["new_steps"][0])]:
            pool.setdefault(v, []).append(dict(idx=p["idx"], side=side, q=q, v=v, ans=ans, ops=R49.operands(st)))
    out, excluded = [], 0
    for p in its:
        rec = {k: p[k] for k in ["idx", "qQ", "qE", "ans_old", "ans_new", "v_old", "v_new", "new_num", "step2", "child"]}
        for typ, v in [("alt", rec["v_new"]), ("same", rec["v_old"])]:
            cand, seen = [], set()
            for d in pool.get(v, []):
                if (d["idx"] != p["idx"] and d["ans"] not in (p["ans_old"], p["ans_new"]) and p["new_num"] not in d["ops"]
                        and d["idx"] not in seen):
                    cand.append(d)
                    seen.add(d["idx"])
            if len(cand) < K:
                break
            rng = np.random.default_rng(zlib.crc32(f"c57-{key}-{p['idx']}-{typ}".encode()))
            rec[typ] = [cand[i] for i in sorted(rng.choice(len(cand), K, replace=False))]
        else:
            out.append(rec)
            continue
        excluded += 1
    return out, excluded


def cmd_donors(a):
    recs = {r["idx"]: r for r in json.load(open(R40.E22 / "data/edits_train.json"))}
    data = D.gsm("train")
    its = {i["idx"]: i for i in items()}
    res = {}
    for key in MODELS:
        fn = OUT / key / "pilot.jsonl"
        if not fn.exists():
            continue
        pil = [json.loads(l) for l in open(fn)]
        bc = [its[r["idx"]] for r in pil if r["okQ"] and r["okE"]]
        rows, ex = build(key, bc, recs, data)
        res[key] = dict(n_read=len(pil), accQ=float(np.mean([r["okQ"] for r in pil])),
                        accE=float(np.mean([r["okE"] for r in pil])), n_both_correct=len(bc), n_receivers=len(rows),
                        n_excluded=ex, receivers=rows)
        print(key, {k: v for k, v in res[key].items() if k != "receivers"})
    C.atomic_json(OUT / "donors.json", res)


def cmd_run(a):
    key = a.model
    _, t, _ = R48.MODELS[key]
    out = OUT / key
    bases = torch.load(R49.BASES / key / "bases.pt")
    W = {k: bases[k].T.float().contiguous().to(R47.DEV) for k in ARMS}
    M = R47.model(key)
    rows = json.load(open(OUT / "donors.json"))[key]["receivers"][: a.limit]
    with open(out / "run.jsonl", "w") as f, torch.no_grad():
        for n, r in enumerate(rows):  # C49's cmd_run body, unchanged
            it = R.Item(M, r["qQ"])
            zQ = it.z0[t - 1]
            rec = dict(idx=r["idx"], clean=it.generate({})[0], donors={})
            for typ, ds in [("own", [dict(idx=r["idx"], side="E", q=r["qE"], ans=r["ans_new"])]), ("alt", r["alt"]),
                            ("same", r["same"])]:
                rec["donors"][typ] = []
                for d in ds:
                    diff = R.Item(M, d["q"]).z0[t - 1] - zQ
                    preds = {k: it.generate({("th", t): (diff @ w.T) @ w})[0] for k, w in W.items()}
                    preds["full"] = it.generate({("th", t): diff})[0]
                    rec["donors"][typ].append(dict(idx=d["idx"], side=d["side"], ans=d["ans"], pred=preds))
            f.write(json.dumps(rec) + "\n")
            f.flush()
    C.log(OUT, f"{key} run done: {len(rows)}")


def boot(x, n=10000, seed=57):
    x = np.asarray(x, float)
    if len(x) < 10:
        return None
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def cmd_analyze(a):
    dn = json.load(open(OUT / "donors.json"))
    c49 = json.load(open(C.RESULTS / "cross_problem_transplant" / "summary.json"))
    summ, md, fig = {}, ["# C57 results: transplants into real GSM8K medication questions (descriptive)", ""], None
    for key in MODELS:
        fn = OUT / key / "run.jsonl"
        if key not in dn or not fn.exists() or fn.stat().st_size == 0:
            continue
        rows = [json.loads(l) for l in open(fn)]
        meta = dn[key]["receivers"]
        rate = A49.per_receiver(rows, meta)
        s = dict(accQ=dn[key]["accQ"], accE=dn[key]["accE"], n_both_correct=dn[key]["n_both_correct"],
                 n_receivers=len(rows), n_child=sum(m["child"] for m in meta[: len(rows)]), alt={}, same_stay={})
        for arm in ["das", "atk", "rand", "full"]:
            for cat in ["compose", "copy", "stay"]:
                x = [rate[r["idx"]]["alt"][arm][cat] for r in rows]
                s["alt"][f"{arm}_{cat}"] = dict(mean=float(np.mean(x)), ci=boot(x))
            s["same_stay"][arm] = float(np.mean([rate[r["idx"]]["same"][arm]["stay"] for r in rows]))
        s["c49"] = c49.get(key, {}).get("rates", {}).get("alt") if isinstance(c49.get(key), dict) else None
        summ[key] = s
        md += [f"## {key}", "", f"Accuracy Q {s['accQ']:.3f}, E {s['accE']:.3f}; both correct {s['n_both_correct']}; "
               f"receivers with donors {s['n_receivers']} (child dose {s['n_child']}). Same-donor stay (das) "
               f"{s['same_stay']['das']:.2f}.", "", "| arm | compose [95% CI] | copy | stay |", "|---|---|---|---|"]
        for arm in ["das", "atk", "rand", "full"]:
            c = s["alt"][f"{arm}_compose"]
            ci = f" [{c['ci'][0]:.2f}, {c['ci'][1]:.2f}]" if c["ci"] else ""
            md.append(f"| {arm} | {c['mean']:.3f}{ci} | {s['alt'][arm + '_copy']['mean']:.3f} | "
                      f"{s['alt'][arm + '_stay']['mean']:.3f} |")
        md.append("")
        if key == "gpt2":  # figure-example rule
            qual = []
            for r in rows:
                m = next(x for x in meta if x["idx"] == r["idx"])
                ok = [d for d in r["donors"]["alt"] if d["pred"]["das"] == m["ans_new"] == d["pred"]["atk"]
                      and all(d["pred"][f"rand{i}"] == m["ans_old"] for i in range(5))]
                if ok:
                    qual.append((m, ok[0], rate[r["idx"]]["alt"]["das"]["compose"]))
            pool = [q for q in qual if q[0]["child"]] or qual
            if pool:
                m, d, rc = sorted(pool, key=lambda q: (-q[2], q[0]["idx"]))[0]
                dq = next(x for x in m["alt"] if x["idx"] == d["idx"] and x["side"] == d["side"])
                fig = dict(receiver=m, donor=dict(dq, ans=d["ans"]), preds=d["pred"], das_compose_rate=rc,
                           n_qualifying=len(qual), n_child_qualifying=sum(q[0]["child"] for q in qual))
                md += [f"Figure example: {len(qual)} qualifying receivers ({fig['n_child_qualifying']} child); chosen "
                       f"{m['idx']} (das compose {rc:.2f}).", f"- Receiver: {m['qQ']} (answer {m['ans_old']}; "
                       f"value {m['v_old']} -> {m['v_new']}, answer {m['ans_new']})",
                       f"- Donor ({d['idx']}-{d['side']}): {dq['q']} (value {dq['v']}, answer {d['ans']})",
                       f"- Predictions: {d['pred']}", ""]
    C.atomic_json(OUT / "summary.json", summ)
    if fig:
        C.atomic_json(OUT / "figure_example.json", fig)
    (OUT / "RESULTS.md").write_text("\n".join(md))
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["items", "pilot", "donors", "run", "analyze"])
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    {"items": cmd_items, "pilot": cmd_pilot, "donors": cmd_donors, "run": cmd_run, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
