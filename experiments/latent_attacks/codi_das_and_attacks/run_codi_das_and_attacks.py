"""CODI-GPT-2: training pairs, DAS position selection and training, attacked units and attacks.

  python run_codi_das_and_attacks.py pairs  --shard i --nshards n          # CODI both-correct GSM8K train E1 pairs
  python run_codi_das_and_attacks.py select --t 1 [2 ...]                  # 1-epoch DAS per thought position (train data only)
  python run_codi_das_and_attacks.py train                                 # full DAS at t* (reads select_*.json)
  python run_codi_das_and_attacks.py units  --split test|valid             # questions answered correctly before and after an edit
  python run_codi_das_and_attacks.py attack --split test|valid --shard i --nshards n
Outputs: results/codi_das_and_attacks/
"""
import argparse
import glob
import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "forward_utils"), str(HERE.parent.parent / "gpt2_coconut_das")]
import latent_forward as C  # noqa: E402
from attack_engine import data as D  # noqa: E402
from attack_engine.engine import Item, pgd_min_norm  # noqa: E402

OUT = Path(os.environ.get("C23_OUT", C.RESULTS / "codi_das_and_attacks"))
E22 = C.PROJECT / "gpt2_coconut_das"
R_DIM, LR, ACCUM, DEV_FRAC = 16, 1e-3, 16, 0.1
EPOCHS = int(os.environ.get("C23_EPOCHS", 4))          # smoke tests only override these two
SELECT_N = int(os.environ.get("C23_SELECT_N", 800))


def model(name):
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    return C.load(name, "cpu", "fp32")


def Rot():
    from run_das import Rot as R22  # the orthogonal-row module of gpt2_coconut_das
    return R22


# ---------------------------------------------------------------- CODI train pairs and DAS

def cmd_pairs(a):
    M = model("codi_gpt2")
    data = C.gsm("train")
    recs = [r for r in json.load(open(E22 / "data/edits_train.json")) if "E1" in r["edits"]][a.shard::a.nshards][: a.limit]
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"pairs_s{a.shard}of{a.nshards}.jsonl", "w") as f:
        for n, r in enumerate(recs):
            ed = r["edits"]["E1"]
            qQ, qE = data[r["idx"]]["question"], ed["question"]
            pQ, pE = Item(M, qQ).generate({})[0], Item(M, qE).generate({})[0]
            f.write(json.dumps(dict(idx=r["idx"], qQ=qQ, qE=qE, ans_old=ed["old_answer"], ans_new=ed["new_answer"],
                                    both_correct=pQ == ed["old_answer"] and pE == ed["new_answer"] and ed["old_answer"] != ed["new_answer"])) + "\n")
            if n % 200 == 0:
                C.log(OUT, f"pairs s{a.shard}: {n}/{len(recs)}")


def load_pairs():
    P = [json.loads(l) for f in sorted(glob.glob(str(OUT / "pairs_s*of*.jsonl"))) for l in open(f)]
    P = [p for p in P if p["both_correct"]]
    qs = sorted({p["idx"] for p in P})
    dev_q = set(int(q) for q in np.random.default_rng(22).choice(qs, max(1, int(DEV_FRAC * len(qs))), replace=False))
    tr = [p for p in P if p["idx"] not in dev_q]
    tr = [tr[i] for i in np.random.default_rng(22).permutation(len(tr))]
    return tr, [p for p in P if p["idx"] in dev_q]


def prepared(M, pairs):
    out = []
    with torch.no_grad():
        for p in pairs:
            it = Item(M, p["qQ"])
            out.append(dict(p, item=it, zQ=it.z0.detach(), zE=Item(M, p["qE"]).z0.detach(), cont=M.answer_ids(p["ans_new"])))
    return out


def interchange_logits(ex, t, W):
    d = ((ex["zE"][t - 1] - ex["zQ"][t - 1]) @ W.T) @ W
    return ex["item"].target_logits({("th", t): d}, ex["cont"])[0]


def iia(exs, t, W):
    with torch.no_grad():
        return float(np.mean([bool((interchange_logits(e, t, W).argmax(-1) == torch.tensor(e["cont"])).all()) for e in exs]))


def rand_W(t, seed=2300):
    g = torch.Generator().manual_seed(seed + t)
    return torch.linalg.qr(torch.randn(768, R_DIM, generator=g))[0].T


def fit(M, tr, dev, t, epochs, tag):
    torch.manual_seed(22)
    rot = Rot()([t], R_DIM)
    opt = torch.optim.Adam(rot.parameters(), lr=LR)
    ce = torch.nn.CrossEntropyLoss()
    rng = np.random.default_rng(22)
    best, log = (-1.0, None, -1), []
    for ep in range(1, epochs + 1):
        opt.zero_grad()
        tot = 0.0
        order = rng.permutation(len(tr))
        for k, i in enumerate(order):
            ex = tr[i]
            loss = ce(interchange_logits(ex, t, rot.W(t)), torch.tensor(ex["cont"])) / ACCUM
            loss.backward()
            tot += float(loss) * ACCUM
            if (k + 1) % ACCUM == 0 or k + 1 == len(order):
                opt.step()
                opt.zero_grad()
            if k % 200 == 0:
                C.log(OUT, f"{tag} t{t} ep{ep} {k}/{len(order)} loss {tot / (k + 1):.3f}")
        d = iia(dev, t, rot.W(t).detach())
        log.append(dict(t=t, epoch=ep, train_loss=tot / len(tr), dev_iia=d))
        C.log(OUT, f"{tag} t{t} ep{ep} dev IIA {d:.3f}")
        if d > best[0]:
            best = (d, {k_: v.detach().clone() for k_, v in rot.state_dict().items()}, ep)
    rot.load_state_dict(best[1])
    return rot, best, log


def cmd_select(a):
    M = model("codi_gpt2")
    tr, dev = load_pairs()
    tr_s, dev_p = prepared(M, tr[:SELECT_N]), prepared(M, dev)
    for t in a.t:
        rot, best, log = fit(M, tr_s, dev_p, t, 1, "select")
        C.atomic_json(OUT / f"select_t{t}.json", dict(t=t, dev_iia=best[0], log=log, n_train=len(tr_s), n_dev=len(dev_p)))


def cmd_train(a):
    sel = [json.load(open(f)) for f in sorted(glob.glob(str(OUT / "select_t*.json")))]
    assert sorted(s["t"] for s in sel) == [1, 2, 3, 4, 5, 6], "position selection incomplete"
    t_star = max(sel, key=lambda s: (s["dev_iia"], -s["t"]))["t"]
    M = model("codi_gpt2")
    tr, dev = load_pairs()
    tr_p, dev_p = prepared(M, tr), prepared(M, dev)
    rot, best, log = fit(M, tr_p, dev_p, t_star, EPOCHS, "train")
    W = rot.W(t_star).detach()
    info = dict(t_star=t_star, selection={s["t"]: s["dev_iia"] for s in sel}, dev_iia=best[0], selected_epoch=best[2], log=log,
                n_train=len(tr_p), n_dev=len(dev_p), random_dev_iia=iia(dev_p, t_star, rand_W(t_star)),
                orth_err=float((W @ W.T - torch.eye(R_DIM)).abs().max()))
    torch.save(dict(W=W, t=t_star, info=info), OUT / "das_codi_gpt2.pt")
    C.atomic_json(OUT / "das_codi_gpt2.json", info)


# ---------------------------------------------------------------- units and attacks

def cmd_units(a):
    M = model("codi_gpt2")
    path = OUT / "units" / f"codi_gpt2_gsm8k_{a.split}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if a.limit:  # smoke tests only: trim the candidate edits
        full = D.edit_pairs
        D.edit_pairs = lambda s: full(s)[: a.limit]
    info = dict(model="codi_gpt2", task="gsm8k", split=a.split, both_correct=len(U))
    Mb = C.load_model("codi_gpt2", device="cpu")  # G3: float32 vs the native bfloat16 model on the first 60 units
    agree = [Item(Mb, u["qQ"]).generate({})[0] == u["ans_old"] for u in U[:60]]
    info["bf16_agreement_first60"] = float(np.mean(agree)) if agree else None
    C.atomic_json(OUT / "units" / f"info_codi_gpt2_gsm8k_{a.split}.json", info)
    print(info)


def subspace():
    ck = torch.load(OUT / "das_codi_gpt2.pt", weights_only=False)
    return ck["W"], ck["t"]


def rand_proj(seed):
    g = torch.Generator().manual_seed(seed)
    Q = torch.linalg.qr(torch.randn(768, R_DIM, generator=g))[0]
    return Q @ Q.T, float((Q.T @ Q - torch.eye(R_DIM)).abs().max())


def cmd_attack(a):
    M = model("codi_gpt2")
    W, t = subspace()
    P = W.T @ W
    U = json.load(open(OUT / "units" / f"codi_gpt2_gsm8k_{a.split}.json"))[a.shard::a.nshards][: a.limit]
    rows, s1 = [], 0
    for n, u in enumerate(U):
        it = Item(M, u["qQ"])
        if it.generate({})[0] != u["ans_old"]:
            s1 += 1
            continue
        cont = M.answer_ids(u["ans_new"])
        r = pgd_min_norm(it, [("th", t)], cont)
        rec = dict(uid=u["uid"], split=u["split"], kind=u["kind"], ans_old=u["ans_old"], ans_new=u["ans_new"], t=t, eps=r["eps"])
        with torch.no_grad():
            zQ, zE = it.z0[t - 1], C.trajectory(M, u["qE"])[t - 1]
            nat = zE - zQ
            rec["das_iia"] = it.generate({("th", t): P @ nat})[0] == u["ans_new"]
            if r["eps"] is not None:
                d = r["delta"][("th", t)].detach().view(-1)
                rec["s2_ok"] = it.generate({("th", t): d})[0] == u["ans_new"]
                Pr, err = rand_proj(23_000 + zlib.crc32(u["uid"].encode()) % 1_000_000)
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
    with open(OUT / "attacks" / f"A2_{a.split}_s{a.shard}of{a.nshards}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    C.atomic_json(OUT / "attacks" / f"sanity_A2_{a.split}_s{a.shard}of{a.nshards}.json",
                  dict(units=len(U), attacked=len(rows), S1_fail=s1, success=sum(r["eps"] is not None for r in rows)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pairs", "select", "train", "units", "attack"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--t", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--split", choices=["test", "valid"])
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"pairs": cmd_pairs, "select": cmd_select, "train": cmd_train, "units": cmd_units, "attack": cmd_attack}[a.cmd](a)


if __name__ == "__main__":
    main()
