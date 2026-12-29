"""The CODI-GPT-2 pipeline (DAS, attacks, attack-derived subspace, interchange, transplants) run on the SIM-CoT
checkpoint.

  python run_simcot_pipeline.py pairs  --shard i --nshards n            # both-correct GSM8K train E1 pairs (C23 cmd_pairs)
  python run_simcot_pipeline.py select --t 1 [2 ...]                    # 1-epoch DAS per thought position (C23 cmd_select)
  python run_simcot_pipeline.py train                                   # 4-epoch DAS at t* (C23 cmd_train)
  python run_simcot_pipeline.py units  --split test|valid               # both-correct units (C23 cmd_units)
  python run_simcot_pipeline.py attack --split S --shard i --nshards n  # C23 cmd_attack; also stores each successful delta
  python run_simcot_pipeline.py build                                   # C48 build (runs C47's geometry)
  python run_simcot_pipeline.py iia --shard i --nshards n               # C48 iia
  python run_simcot_pipeline.py donors                                  # C49 build_donors (data only)
  python run_simcot_pipeline.py transplant --shard i --nshards n        # C49 run
Env: C50_OUT, C50_EPOCHS / C50_SELECT_N (smoke tests only). Outputs: results/simcot_pipeline/
"""
import argparse
import glob
import json
import os
import resource
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cross_problem_transplant"))
import run_cross_problem_transplant as R49  # noqa: E402  (through it C48, C47, C44B, C40, C27, C23)

R48, R47, R23, C = R49.R48, R49.R47, R49.R23, R49.C
D, Item, pgd_min_norm = R23.D, R23.Item, R23.pgd_min_norm
OUT = Path(os.environ.get("C50_OUT", C.RESULTS / "simcot_pipeline"))
NAME, KEY = "simcot_gpt2", "simcot"
EPOCHS = int(os.environ.get("C50_EPOCHS", R23.EPOCHS))
SELECT_N = int(os.environ.get("C50_SELECT_N", R23.SELECT_N))
DAS = OUT / "das"

# ---------------------------------------------------------------- the `simcot` key in the imported modules
R23.OUT = DAS  # C23's pair files, logs and load_pairs() read and write here
R48.OUT = OUT / "c48"
R49.OUT, R49.BASES = OUT / "c49", OUT / "c48"


def das():
    return torch.load(DAS / "das_simcot_gpt2.pt", weights_only=False)


def attack_units():
    """C48's input: successful E1 attacks whose delta regenerates the target (the population of arm_units() for CODI)."""
    out = []
    for f in sorted(glob.glob(str(OUT / "attacks" / "*_s*of*.jsonl"))):
        with np.load(f.replace(".jsonl", ".npz")) as z:
            for l in open(f):
                r = json.loads(l)
                if r["kind"] == "E1" and r["eps"] is not None and r.get("s2_ok"):
                    out.append(dict(uid=r["uid"], qid=r["uid"].rsplit("-", 1)[0], split=r["split"], q=r["qQ"],
                                    ans_old=r["ans_old"], delta=z[r["uid"]].reshape(-1)))
    return out


def register():
    """Point the C47/C48/C49 dispatchers at SIM-CoT (needs t*, so after `train`)."""
    R47.MODELS[KEY] = (NAME, das()["t"], None)  # R48.MODELS is the same dict
    dispatch = [(R47, "train_pairs", lambda: R23.load_pairs()[0]), (R47, "code_basis", lambda: torch.linalg.qr(das()["W"].double().T)[0]),
                (R47, "units", attack_units), (R48, "dev_pairs", lambda: R23.load_pairs()[1]),
                (R49, "all_pairs", lambda: sum(R23.load_pairs(), []))]
    for mod, fn, new in dispatch:
        old = getattr(mod, fn)
        setattr(mod, fn, lambda key, old=old, new=new: new() if key == KEY else old(key))


# ---------------------------------------------------------------- DAS (C23 A2, on SIM-CoT)

def cmd_pairs(a):
    M = R23.model(NAME)
    data = C.gsm("train")
    recs = [r for r in json.load(open(R23.E22 / "data/edits_train.json")) if "E1" in r["edits"]][a.shard::a.nshards][: a.limit]
    with open(DAS / f"pairs_s{a.shard}of{a.nshards}.jsonl", "w") as f:
        for n, r in enumerate(recs):
            ed = r["edits"]["E1"]
            qQ, qE = data[r["idx"]]["question"], ed["question"]
            pQ, pE = Item(M, qQ).generate({})[0], Item(M, qE).generate({})[0]
            f.write(json.dumps(dict(idx=r["idx"], qQ=qQ, qE=qE, ans_old=ed["old_answer"], ans_new=ed["new_answer"],
                                    both_correct=pQ == ed["old_answer"] and pE == ed["new_answer"] and ed["old_answer"] != ed["new_answer"])) + "\n")
            if n % 200 == 0:
                C.log(DAS, f"pairs s{a.shard}: {n}/{len(recs)}")


def cmd_select(a):
    M = R23.model(NAME)
    tr, dev = R23.load_pairs()
    tr_s, dev_p = R23.prepared(M, tr[:SELECT_N]), R23.prepared(M, dev)
    for t in a.t:
        rot, best, log = R23.fit(M, tr_s, dev_p, t, 1, "select")
        C.atomic_json(DAS / f"select_t{t}.json", dict(t=t, dev_iia=best[0], log=log, n_train=len(tr_s), n_dev=len(dev_p)))


def cmd_train(a):
    sel = [json.load(open(f)) for f in sorted(glob.glob(str(DAS / "select_t*.json")))]
    assert sorted(s["t"] for s in sel) == [1, 2, 3, 4, 5, 6], "position selection incomplete"
    t_star = max(sel, key=lambda s: (s["dev_iia"], -s["t"]))["t"]
    M = R23.model(NAME)
    tr, dev = R23.load_pairs()
    tr_p, dev_p = R23.prepared(M, tr), R23.prepared(M, dev)
    rot, best, log = R23.fit(M, tr_p, dev_p, t_star, EPOCHS, "train")
    W = rot.W(t_star).detach()
    info = dict(t_star=t_star, selection={s["t"]: s["dev_iia"] for s in sel}, dev_iia=best[0], selected_epoch=best[2], log=log,
                n_train=len(tr_p), n_dev=len(dev_p), random_dev_iia=R23.iia(dev_p, t_star, R23.rand_W(t_star)),
                orth_err=float((W @ W.T - torch.eye(R23.R_DIM)).abs().max()))
    torch.save(dict(W=W, t=t_star, info=info), DAS / "das_simcot_gpt2.pt")
    C.atomic_json(DAS / "das_simcot_gpt2.json", info)


# ---------------------------------------------------------------- units and attacks (C23 A2, on SIM-CoT)

def cmd_units(a):
    M = R23.model(NAME)
    path = OUT / "units" / f"{NAME}_gsm8k_{a.split}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if a.limit:  # smoke tests only: trim the candidate edits
        full = D.edit_pairs
        D.edit_pairs = lambda s: full(s)[: a.limit]
    U = D.both_correct_units(M, a.split, str(path))
    info = dict(model=NAME, task="gsm8k", split=a.split, both_correct=len(U))
    Mb = C.load_model(NAME, device="cpu")  # G3: float32 vs the native bfloat16 model on the first 60 units
    agree = [Item(Mb, u["qQ"]).generate({})[0] == u["ans_old"] for u in U[:60]]
    info["bf16_agreement_first60"] = float(np.mean(agree)) if agree else None
    C.atomic_json(OUT / "units" / f"info_{a.split}.json", info)
    print(info)


def cmd_attack(a):
    M = R23.model(NAME)
    ck = das()
    W, t = ck["W"], ck["t"]
    P = W.T @ W
    U = json.load(open(OUT / "units" / f"{NAME}_gsm8k_{a.split}.json"))[a.shard::a.nshards][: a.limit]
    rows, vecs, s1 = [], {}, 0
    for n, u in enumerate(U):
        it = Item(M, u["qQ"])
        if it.generate({})[0] != u["ans_old"]:
            s1 += 1
            continue
        cont = M.answer_ids(u["ans_new"])
        r = pgd_min_norm(it, [("th", t)], cont)
        rec = dict(uid=u["uid"], split=u["split"], kind=u["kind"], qQ=u["qQ"], ans_old=u["ans_old"], ans_new=u["ans_new"],
                   t=t, eps=r["eps"])
        with torch.no_grad():
            zQ, zE = it.z0[t - 1], C.trajectory(M, u["qE"])[t - 1]
            nat = zE - zQ
            rec["das_iia"] = it.generate({("th", t): P @ nat})[0] == u["ans_new"]
            if r["eps"] is not None:
                d = r["delta"][("th", t)].detach().view(-1)
                vecs[u["uid"]] = d.numpy()
                rec["s2_ok"] = it.generate({("th", t): d})[0] == u["ans_new"]
                Pr, err = R23.rand_proj(23_000 + zlib.crc32(u["uid"].encode()) % 1_000_000)
                comps = {"zero": torch.zeros_like(d), "full": d, "P": P @ d, "notP": d - P @ d, "Pr": Pr @ d, "notPr": d - Pr @ d}
                preds = {k: it.generate({("th", t): v})[0] for k, v in comps.items()}
                sq = lambda v: float(v @ v)
                rec.update(rel_norm=float(d.norm() / zQ.norm()), f_P=sq(P @ d) / sq(d), f_Pr=sq(Pr @ d) / sq(d),
                           f_nat_P=sq(P @ nat) / max(sq(nat), 1e-12),
                           cos_value=float((P @ d) @ (P @ nat) / ((P @ d).norm() * (P @ nat).norm()).clamp_min(1e-12)),
                           ratio_value=float((P @ d).norm() / (P @ nat).norm().clamp_min(1e-12)), rand_orth_err=err,
                           preds=preds, target={k: v == u["ans_new"] for k, v in preds.items()})
        rows.append(rec)
        if n % 20 == 0:
            C.log(OUT, f"attack {a.split} s{a.shard}: {n + 1}/{len(U)}")
    (OUT / "attacks").mkdir(parents=True, exist_ok=True)
    tag = OUT / "attacks" / f"{a.split}_s{a.shard}of{a.nshards}"
    np.savez(f"{tag}.npz", **vecs)
    with open(f"{tag}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    C.atomic_json(OUT / "attacks" / f"sanity_{a.split}_s{a.shard}of{a.nshards}.json",
                  dict(units=len(U), attacked=len(rows), S1_fail=s1, success=sum(r["eps"] is not None for r in rows)))


# ---------------------------------------------------------------- C47 / C48 / C49 on the `simcot` key

def cmd_build(a):
    register()  # C48's build runs C47's geometry into c48/pca (no stored C47 bases for this model)
    R48.cmd_build(argparse.Namespace(model=KEY, limit=a.limit))


def cmd_iia(a):
    register()
    R48.cmd_iia(argparse.Namespace(model=KEY, shard=a.shard, nshards=a.nshards, limit=a.limit))


def cmd_donors(a):
    register()
    recs = {r["idx"]: r for r in json.load(open(R49.R40.E22 / "data/edits_train.json"))}
    rows, ex = R49.build_donors(KEY, recs, D.gsm("train"))
    print(KEY, "receivers", len(rows), "excluded", ex)
    path = R49.OUT / "donors.json"
    if path.exists() and not a.force:
        sys.exit("donors.json exists (fixed before any model run); pass --force only for a scratch dry run")
    C.atomic_json(path, {KEY: dict(n_receivers=len(rows), n_excluded=ex, receivers=rows)})


def cmd_transplant(a):
    register()
    R49.cmd_run(argparse.Namespace(model=KEY, shard=a.shard, nshards=a.nshards, limit=a.limit))


def main():
    cmds = {"pairs": cmd_pairs, "select": cmd_select, "train": cmd_train, "units": cmd_units, "attack": cmd_attack,
            "build": cmd_build, "iia": cmd_iia, "donors": cmd_donors, "transplant": cmd_transplant}
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=list(cmds))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--t", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--split", choices=["test", "valid"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for d in (OUT, DAS, R48.OUT, R49.OUT, OUT / "logs"):
        d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cmds[a.cmd](a)
    with open(OUT / "logs" / "resources.jsonl", "a") as f:  # wall time and peak resident memory per command
        f.write(json.dumps(dict(cmd=a.cmd, split=a.split, shard=a.shard, nshards=a.nshards, t=a.t if a.cmd == "select" else None,
                                limit=a.limit, wall_s=round(time.time() - t0, 1), threads=os.environ.get("OMP_NUM_THREADS"),
                                peak_rss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2))) + "\n")


if __name__ == "__main__":
    main()
