"""Cross-problem transplant: inject the subspace component of an unrelated problem with the same first intermediate value
and classify the receiver's answer (uses the value / copies the donor's answer / unchanged / other).

  python run_cross_problem_transplant.py donors                                   (data only, all models -> donors.json)
  python run_cross_problem_transplant.py run --model gpt2|codi|llama [--shard i --nshards n] [--limit N]
Env: C49_OUT, C47_DEVICE (default cpu). Outputs: results/cross_problem_transplant/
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
sys.path.insert(0, str(HERE.parent / "attack_derived_subspace"))
import run_attack_derived_subspace as R48  # noqa: E402  (dev pairs, bases; through it C47, C44B, C40, C27, C23)

R47, R44B, R40, R27, R23, C = R48.R47, R48.R44B, R48.R40, R48.R27, R48.R23, R48.C
R = R44B.R  # engine (Item)
sys.path.insert(0, str(HERE.parent))
from attack_engine import data as D  # noqa: E402
OUT = Path(os.environ.get("C49_OUT", C.RESULTS / "cross_problem_transplant"))
BASES = C.RESULTS / "attack_derived_subspace"
K, ARMS = 4, ["das", "atk"] + [f"rand{j}" for j in range(R48.N_RAND)]


def all_pairs(key):
    if key == "gpt2":
        return R40.train_pairs()
    tr, dev = R23.load_pairs() if key == "codi" else R27.load_pairs()
    return tr + dev


def operands(step):
    return re.findall(r"\d+(?:\.\d+)?", step.split("=")[0])


def build_donors(key, recs, data):
    pool = {}
    for p in all_pairs(key):
        ed = recs[p["idx"]]["edits"]["E1"]
        for side, q, v, ans, st in [("Q", p["qQ"], ed["old_results"][0], ed["old_answer"], data[p["idx"]]["steps"][0]),
                                    ("E", p["qE"], ed["new_results"][0], ed["new_answer"], ed["new_steps"][0])]:
            pool.setdefault(v, []).append(dict(idx=p["idx"], side=side, q=q, v=v, ans=ans, ops=operands(st)))
    out, excluded = [], 0
    for p in R48.dev_pairs(key):
        ed = recs[p["idx"]]["edits"]["E1"]
        rec = dict(idx=p["idx"], qQ=p["qQ"], qE=p["qE"], ans_old=p["ans_old"], ans_new=p["ans_new"],
                   v_old=ed["old_results"][0], v_new=ed["new_results"][0], new_num=ed["new_num"],
                   step2=data[p["idx"]]["steps"][1] if len(data[p["idx"]]["steps"]) > 1 else None)
        for typ, v in [("alt", rec["v_new"]), ("same", rec["v_old"])]:
            cand, seen = [], set()
            for d in pool.get(v, []):
                if (d["idx"] != p["idx"] and d["ans"] not in (p["ans_old"], p["ans_new"]) and ed["new_num"] not in d["ops"]
                        and d["idx"] not in seen):
                    cand.append(d)
                    seen.add(d["idx"])  # at most one donor per donor question (first in pool order: deterministic)
            if len(cand) < K:
                break
            rng = np.random.default_rng(zlib.crc32(f"c49-{key}-{p['idx']}-{typ}".encode()))
            rec[typ] = [cand[i] for i in sorted(rng.choice(len(cand), K, replace=False))]
        else:
            out.append(rec)
            continue
        excluded += 1
    return out, excluded


def cmd_donors(a):
    recs = {r["idx"]: r for r in json.load(open(R40.E22 / "data/edits_train.json"))}
    data = D.gsm("train")
    res = {}
    for key in R48.MODELS:
        rows, ex = build_donors(key, recs, data)
        res[key] = dict(n_receivers=len(rows), n_excluded=ex, receivers=rows)
        print(key, "receivers", len(rows), "excluded", ex)
    if (OUT / "donors.json").exists() and not a.force:
        sys.exit("donors.json exists (fixed before any model run); pass --force only for a scratch dry run")
    C.atomic_json(OUT / "donors.json", res)


def cmd_run(a):
    key = a.model
    _, t, _ = R48.MODELS[key]
    out = OUT / key
    out.mkdir(parents=True, exist_ok=True)
    bases = torch.load(BASES / key / "bases.pt")
    W = {k: bases[k].T.float().contiguous() for k in ARMS}
    M = R47.model(key)
    rows = json.load(open(OUT / "donors.json"))[key]["receivers"][a.shard::a.nshards][: a.limit]
    with open(out / f"run_s{a.shard}of{a.nshards}.jsonl", "w") as f, torch.no_grad():
        for n, r in enumerate(rows):
            it = R.Item(M, r["qQ"])
            zQ = it.z0[t - 1]
            rec = dict(idx=r["idx"], clean=it.generate({})[0], donors={})
            for typ, ds in [("own", [dict(idx=r["idx"], side="E", q=r["qE"], ans=r["ans_new"])]), ("alt", r["alt"]), ("same", r["same"])]:
                rec["donors"][typ] = []
                for d in ds:
                    diff = R.Item(M, d["q"]).z0[t - 1] - zQ
                    preds = {k: it.generate({("th", t): (diff @ w.T) @ w})[0] for k, w in W.items()}
                    preds["full"] = it.generate({("th", t): diff})[0]
                    rec["donors"][typ].append(dict(idx=d["idx"], side=d["side"], ans=d["ans"], pred=preds))
            f.write(json.dumps(rec) + "\n")
            f.flush()
            C.log(OUT, f"{key} run s{a.shard}: {n + 1}/{len(rows)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["donors", "run"])
    ap.add_argument("--model", choices=sorted(R48.MODELS))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (cmd_donors if a.cmd == "donors" else cmd_run)(a)


if __name__ == "__main__":
    main()
