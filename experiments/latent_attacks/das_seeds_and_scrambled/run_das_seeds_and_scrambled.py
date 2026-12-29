"""Extra-seed and fully scrambled-target DAS subspaces for GPT-2 Coconut, and the attacks' energy shares in them.

  python run_das_seeds_and_scrambled.py train   --name seed23|seed24|scram|scram2   [--limit N]      (GPU recommended)
  python run_das_seeds_and_scrambled.py measure --name ... [--shard i --nshards n]                   (CPU; gain-matched controls)
Outputs: results/das_seeds_and_scrambled/
"""
import argparse
import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CYBER = HERE.parent
sys.path[:0] = [str(CYBER / "stored_attacks"), str(CYBER / "readout_jacobian"), str(CYBER / "matched_controls")]
import stored_attacks as R  # noqa: E402  (attacked questions, stored vectors and subspaces)
import readout_tools as R31  # noqa: E402
import run_matched_controls_pilot as R34  # noqa: E402  (gain-matched construction and acceptance rules; unchanged)
from run_attack_energy_in_das import c1_units  # noqa: E402

C = R.C
OUT = Path(os.environ.get("C40_OUT", C.RESULTS / "das_seeds_and_scrambled"))
E22 = C.PROJECT / "gpt2_coconut_das"
DEV = os.environ.get("C40_DEVICE", "cuda")
F64, T, RANK, EPOCHS, LR, ACCUM, DEV_FRAC = torch.float64, 2, 16, 4, 1e-3, 16, 0.1
SEEDS = {"seed23": 23, "seed24": 24, "scram": 23, "scram2": 24}
SCRAMBLED = {"scram", "scram2"}


def model():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    return C.load("gpt2_coconut", DEV, "fp32")


def train_pairs():
    """E1 train-split pairs the model answers correctly both ways (Exp 22's own screening file)."""
    scr = {(r["idx"], r["kind"]): r for r in map(json.loads, open(E22 / "data/train_pairs.jsonl"))}
    data = C.gsm("train")
    out = []
    for rec in json.load(open(E22 / "data/edits_train.json")):
        ed = rec["edits"].get("E1")
        s = scr.get((rec["idx"], "E1"))
        if ed and s and s["both_correct"]:
            out.append(dict(idx=rec["idx"], qQ=data[rec["idx"]]["question"], qE=ed["question"],
                            ans_old=ed["old_answer"], ans_new=ed["new_answer"]))
    return out


def split_pairs(P):
    qs = sorted({p["idx"] for p in P})
    dev_q = set(int(q) for q in np.random.default_rng(22).choice(qs, max(1, int(DEV_FRAC * len(qs))), replace=False))
    tr = [p for p in P if p["idx"] not in dev_q]
    return [tr[i] for i in np.random.default_rng(22).permutation(len(tr))], [p for p in P if p["idx"] in dev_q]


def prepared(M, pairs):
    with torch.no_grad():
        return [dict(p, item=(it := R.Item(M, p["qQ"])), zQ=it.z0.detach(), zE=R.Item(M, p["qE"]).z0.detach(),
                     cont=M.answer_ids(p["ans_new"])) for p in pairs]


def scramble(exs, seed):
    """Assign each example another example's target continuation (no fixed point, differing answers).

    A seeded permutation is drawn, then each invalid position is repaired by swapping with a random partner for which
    both positions become valid (Amendment 1: whole-permutation rejection has success probability ~e^-17 at n = 2178).
    """
    rng = np.random.default_rng(seed)
    n = len(exs)

    def ok(i, j):
        return i != j and exs[i]["ans_new"] != exs[j]["ans_new"] and list(exs[i]["cont"]) != list(exs[j]["cont"])

    perm = rng.permutation(n)
    for _ in range(100):
        bad = [i for i in range(n) if not ok(i, perm[i])]
        if not bad:
            break
        for i in bad:
            if ok(i, perm[i]):
                continue
            for j in rng.permutation(n):
                if ok(i, perm[j]) and ok(j, perm[i]):
                    perm[i], perm[j] = perm[j], perm[i]
                    break
    else:
        raise RuntimeError("no valid scramble found")
    assert sorted(perm) == list(range(n)) and all(ok(i, perm[i]) for i in range(n))
    return [dict(e, cont=exs[perm[i]]["cont"], scram_from=exs[perm[i]]["idx"], scram_ans=exs[perm[i]]["ans_new"])
            for i, e in enumerate(exs)]


def interchange_logits(ex, W):
    d = ((ex["zE"][T - 1] - ex["zQ"][T - 1]) @ W.T) @ W
    return ex["item"].target_logits({("th", T): d}, ex["cont"])[0]


def iia(exs, W):
    with torch.no_grad():
        return float(np.mean([bool((interchange_logits(e, W).argmax(-1) == torch.tensor(e["cont"], device=W.device)).all()) for e in exs]))


def cmd_train(a):
    sys.path.insert(0, str(E22))
    from run_das import Rot  # Exp 22's own orthonormal-rotation module (file unchanged)
    import run_das
    M = model()
    run_das.H = M.base_causallm.config.hidden_size
    tr, dev = split_pairs(train_pairs())
    tr_p, dev_p = prepared(M, tr[: a.limit]), prepared(M, dev[: a.limit])
    if a.name in SCRAMBLED:
        tr_p = scramble(tr_p, SEEDS[a.name])
        C.atomic_json(OUT / f"scramble_{a.name}.json",  # fixed before training; audited by the validity gate
                      [dict(idx=e["idx"], ans_true=e["ans_new"], scram_from=e["scram_from"], ans_assigned=e["scram_ans"])
                       for e in tr_p])
    torch.manual_seed(SEEDS[a.name])
    rot = Rot([T], RANK).to(DEV)
    opt = torch.optim.Adam(rot.parameters(), lr=LR)
    ce = torch.nn.CrossEntropyLoss()
    rng = np.random.default_rng(SEEDS[a.name])
    best, log = (-1.0, None, -1), []
    for ep in range(1, (EPOCHS if not a.limit else 1) + 1):
        opt.zero_grad()
        tot = 0.0
        order = rng.permutation(len(tr_p))
        for k, i in enumerate(order):
            ex = tr_p[i]
            loss = ce(interchange_logits(ex, rot.W(T)), torch.tensor(ex["cont"], device=DEV)) / ACCUM
            loss.backward()
            tot += float(loss) * ACCUM
            if (k + 1) % ACCUM == 0 or k + 1 == len(order):
                opt.step()
                opt.zero_grad()
            if k % 200 == 0:
                C.log(OUT, f"{a.name} ep{ep} {k}/{len(order)} loss {tot / (k + 1):.3f}")
        W = rot.W(T).detach()
        d_true = iia(dev_p, W)
        log.append(dict(epoch=ep, train_loss=tot / len(tr_p), dev_iia=d_true))
        C.log(OUT, f"{a.name} ep{ep} dev IIA {d_true:.3f}")
        if d_true > best[0] or a.name in SCRAMBLED:  # scrambled runs have no meaningful selection signal: keep the last epoch
            best = (d_true, {k_: v.detach().clone() for k_, v in rot.state_dict().items()}, ep)
    rot.load_state_dict(best[1])
    W = rot.W(T).detach().cpu()
    info = dict(name=a.name, seed=SEEDS[a.name], scrambled=a.name in SCRAMBLED, dev_iia=best[0], selected_epoch=best[2],
                log=log, n_train=len(tr_p), n_dev=len(dev_p), epochs=EPOCHS if not a.limit else 1,
                orth_err=float((W @ W.T - torch.eye(RANK)).abs().max()))
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(dict(W=W, t=T, info=info), OUT / f"das_{a.name}.pt")
    C.atomic_json(OUT / f"das_{a.name}.json", info)
    print(json.dumps(info["log"]))


def load_sub(name):
    if name == "orig":
        W, _ = R.arm_subspace("C21")
        return torch.linalg.qr(W.double().T.cpu())[0]
    ck = torch.load(OUT / f"das_{name}.pt", weights_only=False)
    return torch.linalg.qr(ck["W"].double().T)[0]


def cmd_measure(a):
    """Energy shares of C1's stored vectors in every subspace, and gain-matched controls on the C34-pilot questions."""
    names = ["orig", "seed23", "seed24", "scram", "scram2"]
    subs = {n: load_sub(n) for n in names if n == "orig" or (OUT / f"das_{n}.pt").exists()}
    Q0 = subs["orig"]
    rows_c1, vecs = c1_units()
    U = [u for u in R.arm_units("C21")]
    pilot = {q: v for q, v in R34.pilot_questions().items()}
    M = R.R23.model("gpt2_coconut")
    e2 = {r["uid"]: r for r in R34.jl(C.RESULTS / "attack_energy_in_das/units.jsonl") if r["kind"] == "E2" and r["target"]["full"]}
    todo = U[a.shard::a.nshards][: a.limit]
    out = []
    for n, u in enumerate(todo):
        q = u["uid"].rsplit("-", 1)[0]
        d = torch.as_tensor(u["delta"], dtype=F64)
        rec = dict(uid=u["uid"], qid=q, split=u["role"], kind="E1",
                   f={k: float((B.T @ d).pow(2).sum() / (d @ d)) for k, B in subs.items()},
                   overlap={k: float((Q0.T @ B).pow(2).sum()) / RANK for k, B in subs.items() if k != "orig"})
        key = f"{q}-E2"
        if key in e2:
            d2 = torch.as_tensor(vecs[f"{key}|th2|delta"].reshape(-1), dtype=F64)
            rec["f_E2"] = {k: float((B.T @ d2).pow(2).sum() / (d2 @ d2)) for k, B in subs.items()}
        if q in pilot:  # gain-matched control per subspace (C34's construction and gates)
            it = R.Item(M, u["q"])
            F = R31.Readout(it, T, M.answer_ids(u["ans_old"]))
            gen = torch.Generator().manual_seed(zlib.crc32(f"c40-gm-{q}".encode()))
            V, S = R34.topk(F, gen, R34.TOPK)
            tails = []
            for _ in range(R34.N_TAIL):
                rv = torch.randn(d.shape[0], generator=gen, dtype=F64)
                rv = rv - V @ (V.T @ rv)
                tails.append(float(F.jv(rv / rv.norm())[0].pow(2).sum()))
            G = V @ torch.diag(S ** 2) @ V.T + float(np.mean(tails)) * (torch.eye(d.shape[0], dtype=F64) - V @ V.T)
            rec["gm"] = {}
            for k, B in subs.items():
                lam = torch.linalg.eigvalsh(B.T @ G @ B).flip(0)
                Bp = R.complement(B @ B.T)
                mu, Uu = torch.linalg.eigh(Bp.T @ G @ Bp)
                mu, Uu = mu.flip(0), Uu.flip(1)
                nc = len(mu)
                tol = 1e-9 * float(mu[0])
                feas = all(float(mu[nc - RANK + i]) - tol <= float(lam[i]) <= float(mu[i]) + tol for i in range(RANK))
                lam_fd = R34.fd_spectrum(F, B)
                m_err = float(torch.median((lam_fd / lam).log().abs()))
                cell = dict(feasible=feas, model_err=m_err, model_ok=m_err <= R34.ACC_MODEL, shares=[], errs=[])
                if feas and cell["model_ok"]:
                    for j in range(R34.K_GM):
                        gg = torch.Generator().manual_seed(zlib.crc32(f"c40-gm-{q}-{k}-{j}".encode()))
                        Bc = R34.gm_draw(mu, Uu, lam, gg)
                        if Bc is None:
                            continue
                        Bg = Bp @ Bc
                        lam_gm = R34.fd_spectrum(F, Bg)
                        err_max = float((lam_gm / lam_fd).log().abs().max())
                        err_tr = float(abs(np.log(float(lam_gm.sum()) / float(lam_fd.sum()))))
                        if err_max <= R34.ACC_MAX and err_tr <= R34.ACC_TRACE:
                            cell["shares"].append(float((Bg.T @ d).pow(2).sum() / (d @ d)))
                            cell["errs"].append(err_max)
                rec["gm"][k] = cell
        out.append(rec)
        C.log(OUT, f"measure s{a.shard}: {n + 1}/{len(todo)}")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"shares_s{a.shard}of{a.nshards}.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "measure"])
    ap.add_argument("--name", default="seed23")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (cmd_train if a.cmd == "train" else cmd_measure)(a)


if __name__ == "__main__":
    main()
