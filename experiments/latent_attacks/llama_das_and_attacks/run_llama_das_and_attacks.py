"""Llama-3.2-1B Coconut: training pairs, DAS position selection and training, attacked units, attacks and controls.

  python run_llama_das_and_attacks.py pairs | select [--t 1 ...] | train | units --split S | attack --split S | controls   [--limit N]
Env: C27_DEVICE (default cuda), C27_OUT. Outputs: results/llama_das_and_attacks/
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
CYBER = HERE.parent
sys.path[:0] = [str(CYBER / "value_swap_in_attacks")]
import run_value_swap_in_attacks as R26  # noqa: E402  (C26's V2 rule and log-prob helper, unchanged)

R25, R23, C = R26.R, R26.R.R23, R26.C  # stored_attacks constructions, C23 constants, latent_forward
from attack_engine import data as D  # noqa: E402
from attack_engine.engine import Item, pgd_min_norm  # noqa: E402

OUT = Path(os.environ.get("C27_OUT", C.RESULTS / "llama_das_and_attacks"))
DEV = os.environ.get("C27_DEVICE", "cuda")
NAME = "llama_coconut"
E14 = C.PROJECT / "input_edits/data"
R_DIM, LR, ACCUM, DEV_FRAC, EPOCHS, SELECT_N = R23.R_DIM, R23.LR, R23.ACCUM, R23.DEV_FRAC, 4, 800
F64 = torch.float64


def model():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    M = C.load(NAME, DEV, "fp32")
    hid = M.base_causallm.config.hidden_size
    sys.path.insert(0, str(C.PROJECT / "gpt2_coconut_das"))
    import run_das
    run_das.H = hid  # Exp 22's Rot reads its module-level hidden size at construction
    R25.H = hid        # complement() likewise
    return M, hid


# ---------------------------------------------------------------- DAS (C23's rule, device-aware)

def cmd_pairs(a):
    M, _ = model()
    data = C.gsm("train")
    recs = [r for r in json.load(open(R23.E22 / "data/edits_train.json")) if "E1" in r["edits"]][: a.limit]
    with open(OUT / "pairs.jsonl", "w") as f, torch.no_grad():
        for n, r in enumerate(recs):
            ed = r["edits"]["E1"]
            qQ, qE = data[r["idx"]]["question"], ed["question"]
            pQ, pE = Item(M, qQ).generate({})[0], Item(M, qE).generate({})[0]
            f.write(json.dumps(dict(idx=r["idx"], qQ=qQ, qE=qE, ans_old=ed["old_answer"], ans_new=ed["new_answer"],
                                    both_correct=pQ == ed["old_answer"] and pE == ed["new_answer"] and ed["old_answer"] != ed["new_answer"])) + "\n")
            if n % 200 == 0:
                C.log(OUT, f"pairs {n}/{len(recs)}")


def load_pairs():
    P = [p for p in map(json.loads, open(OUT / "pairs.jsonl")) if p["both_correct"]]
    qs = sorted({p["idx"] for p in P})
    dev_q = set(int(q) for q in np.random.default_rng(22).choice(qs, max(1, int(DEV_FRAC * len(qs))), replace=False))
    tr = [p for p in P if p["idx"] not in dev_q]
    tr = [tr[i] for i in np.random.default_rng(22).permutation(len(tr))]
    return tr, [p for p in P if p["idx"] in dev_q]


def prepared(M, pairs):
    with torch.no_grad():
        return [dict(p, item=(it := Item(M, p["qQ"])), zQ=it.z0.detach(), zE=Item(M, p["qE"]).z0.detach(),
                     cont=torch.tensor(M.answer_ids(p["ans_new"]), device=DEV)) for p in pairs]


def interchange_logits(ex, t, W):
    d = ((ex["zE"][t - 1] - ex["zQ"][t - 1]) @ W.T) @ W
    return ex["item"].target_logits({("th", t): d}, ex["cont"].tolist())[0]


def iia(exs, t, W):
    with torch.no_grad():
        return float(np.mean([bool((interchange_logits(e, t, W).argmax(-1) == e["cont"]).all()) for e in exs]))


def rand_basis(hid, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.linalg.qr(torch.randn(hid, R_DIM, generator=g))[0]  # [hid, 16] orthonormal columns


def fit(tr, dev, t, epochs, tag):
    from run_das import Rot
    torch.manual_seed(22)
    rot = Rot([t], R_DIM).to(DEV)
    opt = torch.optim.Adam(rot.parameters(), lr=LR)
    ce = torch.nn.CrossEntropyLoss()
    rng = np.random.default_rng(22)
    best, log = (-1.0, None, -1), []
    for ep in range(1, epochs + 1):
        opt.zero_grad()
        tot = 0.0
        order = rng.permutation(len(tr))
        for k, i in enumerate(order):
            loss = ce(interchange_logits(tr[i], t, rot.W(t)), tr[i]["cont"]) / ACCUM
            loss.backward()
            tot += float(loss) * ACCUM
            if (k + 1) % ACCUM == 0 or k + 1 == len(order):
                opt.step()
                opt.zero_grad()
        d = iia(dev, t, rot.W(t).detach())
        log.append(dict(t=t, epoch=ep, train_loss=tot / max(len(tr), 1), dev_iia=d))
        C.log(OUT, f"{tag} t{t} ep{ep} dev IIA {d:.3f}")
        if d > best[0]:
            best = (d, {k_: v.detach().clone() for k_, v in rot.state_dict().items()}, ep)
    rot.load_state_dict(best[1])
    return rot, best, log


def cmd_select(a):
    M, _ = model()
    tr, dev = load_pairs()
    tr_s, dev_p = prepared(M, tr[: a.limit or SELECT_N]), prepared(M, dev[: a.limit])
    for t in a.t:
        _, best, log = fit(tr_s, dev_p, t, 1, "select")
        C.atomic_json(OUT / f"select_t{t}.json", dict(t=t, dev_iia=best[0], log=log, n_train=len(tr_s), n_dev=len(dev_p)))


def cmd_train(a):
    sel = [json.load(open(f)) for f in sorted(glob.glob(str(OUT / "select_t*.json")))]
    assert sorted(s["t"] for s in sel) == [1, 2, 3, 4, 5, 6], "position selection incomplete"
    t_star = max(sel, key=lambda s: (s["dev_iia"], -s["t"]))["t"]
    M, hid = model()
    tr, dev = load_pairs()
    tr_p, dev_p = prepared(M, tr[: a.limit]), prepared(M, dev[: a.limit])
    rot, best, log = fit(tr_p, dev_p, t_star, EPOCHS if not a.limit else 1, "train")
    W = rot.W(t_star).detach()
    info = dict(t_star=t_star, selection={s["t"]: s["dev_iia"] for s in sel}, dev_iia=best[0], selected_epoch=best[2], log=log,
                n_train=len(tr_p), n_dev=len(dev_p), random_dev_iia=iia(dev_p, t_star, rand_basis(hid, 2700 + t_star).T.to(DEV)),
                orth_err=float((W @ W.T - torch.eye(R_DIM, device=W.device)).abs().max()), hidden=hid)
    torch.save(dict(W=W.cpu(), t=t_star, info=info), OUT / "das_llama.pt")
    C.atomic_json(OUT / "das_llama.json", info)


# ---------------------------------------------------------------- units, attack, controls

def cmd_units(a):
    M, _ = model()
    path = OUT / "units" / f"{a.split}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if a.limit:  # smoke tests only
        full = D.edit_pairs
        D.edit_pairs = lambda s: full(s)[: a.limit]
    U = D.both_correct_units(M, a.split, str(path))
    info = dict(split=a.split, both_correct=len(U), E1=sum(u["kind"] == "E1" for u in U))
    with torch.no_grad():
        Mn = C.load_model(NAME, device=DEV)  # native dtype, G0
        info["native_agreement_first60"] = float(np.mean([Item(Mn, u["qQ"]).generate({})[0] == u["ans_old"] for u in U[:60]])) if U else None
    C.atomic_json(OUT / "units" / f"info_{a.split}.json", info)
    print(info)


def subspace():
    ck = torch.load(OUT / "das_llama.pt", weights_only=False)
    return ck["W"].double(), ck["t"]


def cmd_attack(a):
    M, hid = model()
    W, t = subspace()
    Q16 = torch.linalg.qr(W.T)[0]
    P = Q16 @ Q16.T
    U = [u for u in json.load(open(OUT / "units" / f"{a.split}.json")) if u["kind"] == "E1"][a.shard::a.nshards][: a.limit]
    rows, vecs = [], {}
    for n, u in enumerate(U):
        it = Item(M, u["qQ"])
        if it.generate({})[0] != u["ans_old"]:
            continue
        r = pgd_min_norm(it, [("th", t)], M.answer_ids(u["ans_new"]))
        rec = dict(uid=u["uid"], split=u["split"], idx=u["idx"], qQ=u["qQ"], qE=u["qE"], ans_old=u["ans_old"], ans_new=u["ans_new"],
                   t=t, eps=r["eps"])
        if r["eps"] is not None:
            d = r["delta"][("th", t)].detach().view(-1).double().cpu()
            seed = 27_000 + zlib.crc32(u["uid"].encode()) % 1_000_000
            Qr = rand_basis(hid, seed).double()
            Pr = Qr @ Qr.T
            comps = {"zero": torch.zeros_like(d), "full": d, "P": P @ d, "notP": d - P @ d, "Pr": Pr @ d, "notPr": d - Pr @ d}
            with torch.no_grad():
                preds = {k: it.generate({("th", t): v.float().to(DEV)})[0] for k, v in comps.items()}
            sq = lambda v: float(v @ v)
            rec.update(seed=seed, f_P=sq(P @ d) / sq(d), f_Pr=sq(Pr @ d) / sq(d), preds=preds,
                       target={k: v == u["ans_new"] for k, v in preds.items()},
                       rand_orth_err=float((Qr.T @ Qr - torch.eye(R_DIM, dtype=F64)).abs().max()))
            vecs[u["uid"]] = d.float().numpy()
        rows.append(rec)
        if n % 20 == 0:
            C.log(OUT, f"attack {a.split} s{a.shard}: {n + 1}/{len(U)}")
    (OUT / "attacks").mkdir(parents=True, exist_ok=True)
    tag = f"{a.split}_s{a.shard}of{a.nshards}"
    np.savez(OUT / "attacks" / f"deltas_{tag}.npz", **vecs)
    with open(OUT / "attacks" / f"{tag}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def cmd_controls(a):
    M, hid = model()
    W, t = subspace()
    Q16 = torch.linalg.qr(W.T)[0]
    P = Q16 @ Q16.T
    rows = [r for f in sorted(glob.glob(str(OUT / "attacks" / "*.jsonl"))) for r in map(json.loads, open(f))]
    rows = [r for r in rows if r["eps"] is not None and r["target"]["full"]][: a.limit]
    vecs = {}
    for f in glob.glob(str(OUT / "attacks" / "deltas_*.npz")):
        with np.load(f) as z:
            vecs.update({k: z[k] for k in z.files})
    resid = {s: torch.stack([torch.as_tensor(vecs[r["uid"]], dtype=F64) for r in rows if r["split"] == s]) for s in ["test", "valid"]}
    resid = {k: v - v @ P for k, v in resid.items()}
    bases = {s: R25.pca_basis(P, resid[o], 27_500 + (s == "valid")) for s, o in [("test", "valid"), ("valid", "test")]}
    Bc = R25.complement(P)
    edits = {s: {r["idx"]: r for r in json.load(open(E14 / f"edits_{s}.json"))} for s in ["test", "valid"]}
    data = {s: C.gsm(s) for s in ["test", "valid"]}
    out = []
    for n, r in enumerate(rows):
        d = torch.as_tensor(vecs[r["uid"]], dtype=F64)
        Pd, dperp = P @ d, d - P @ d
        E, nd, s = float(Pd @ Pd), float(d.norm()), float(Pd.norm())
        f = E / nd ** 2
        comps = {"notP_rescaled": dperp * nd / dperp.norm()}
        rec = dict(uid=r["uid"], split=r["split"], f_P=f, feasible=f <= 0.5, checks={})
        if rec["feasible"]:
            for key, B in [("em_rand", Bc @ R25.haar(Bc.shape[1], r["seed"] + 7)), ("em_pca", bases[r["split"]][0])]:
                d2 = R25.remove_energy(d, B, E)[0]
                comps[key] = d2
                comps[f"{key}_rescaled"] = d2 * nd / d2.norm()
                rec["checks"][f"{key}_energy"] = abs((nd ** 2 - float(d2 @ d2)) - E) / E
        it = Item(M, r["qQ"])
        e1 = edits[r["split"]][r["idx"]]["edits"]["E1"]
        v2 = R26.v2_edit(data[r["split"]][r["idx"]], e1, M.tok, r["uid"])
        with torch.no_grad():
            if v2 is not None and Item(M, v2["question"]).generate({})[0] == v2["answer"]:
                zQ = it.z0[t - 1].double().cpu()
                c1 = P @ (Item(M, r["qE"]).z0[t - 1].double().cpu() - zQ)
                c2 = P @ (Item(M, v2["question"]).z0[t - 1].double().cpu() - zQ)
                g = torch.Generator().manual_seed(r["seed"] + 11)
                w = torch.randn(R_DIM, generator=g, dtype=F64)
                comps.update(swap_V2=dperp + s * c2 / c2.norm(), swap_V1=dperp + s * c1 / c1.norm(),
                             swap_rand=dperp + s * (Q16 @ (w / w.norm())), codeV2_only=s * c2 / c2.norm(), das_V2=c2)
                rec["checks"]["swap_norm"] = abs(float(comps["swap_V2"].norm()) - nd) / nd
                rec["v2"] = v2
            preds = {k: it.generate({("th", t): v.float().to(DEV)})[0] for k, v in comps.items()}
        rec.update(preds=preds, target={k: p == r["ans_new"] for k, p in preds.items()},
                   v2_hit={k: p == v2["answer"] for k, p in preds.items()} if "v2" in rec else None,
                   v1_hit_swap=preds.get("swap_V2") == r["ans_new"] if "v2" in rec else None)
        out.append(rec)
        if n % 20 == 0:
            C.log(OUT, f"controls {n + 1}/{len(rows)}")
    with open(OUT / "controls.jsonl", "w") as fh:
        for x in out:
            fh.write(json.dumps(x) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pairs", "select", "train", "units", "attack", "controls"])
    ap.add_argument("--t", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--split")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"pairs": cmd_pairs, "select": cmd_select, "train": cmd_train, "units": cmd_units, "attack": cmd_attack,
     "controls": cmd_controls}[a.cmd](a)


if __name__ == "__main__":
    main()
