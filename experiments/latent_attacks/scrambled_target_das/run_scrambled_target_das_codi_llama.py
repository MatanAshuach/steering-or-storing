"""Scrambled-target DAS subspaces for CODI-GPT-2 (thought 5) and Llama-3.2-1B Coconut (thought 1).

  python run_scrambled_target_das_codi_llama.py train   --model codi|llama --name a0|a25|a50|a75|a100|b0|...|b100 [--limit N]   (GPU)
  python run_scrambled_target_das_codi_llama.py measure --model codi|llama [--shard i --nshards n] [--limit N]
Env: C44B_DEVICE (default cuda), C44B_OUT. Outputs: results/scrambled_target_das_codi_llama/
"""
import argparse
import glob
import json
import math
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CYBER = HERE.parent
sys.path[:0] = [str(CYBER / "das_seeds_and_scrambled"), str(CYBER / "matched_controls"), str(CYBER / "llama_das_and_attacks")]
import run_das_seeds_and_scrambled as R40  # noqa: E402  (C40's derangement with swap repair)
import run_matched_controls as R34X  # noqa: E402  (ReadoutD, complement; C34's constants and gain-matched pieces via R34)
import run_llama_das_and_attacks as R27  # noqa: E402  (Llama model, pairs, subspace)

R, R34, C = R34X.R, R34X.R34, R34X.C
R23 = R.R23
OUT = Path(os.environ.get("C44B_OUT", C.RESULTS / "scrambled_target_das_codi_llama"))
DEV = os.environ.get("C44B_DEVICE", "cuda")
F64, RANK, EPOCHS, LR, ACCUM = torch.float64, 16, 4, 1e-3, 16
MODELS = {"codi": ("codi_gpt2", 5, "A2"), "llama": ("llama_coconut", 1, "L1")}
SERIES = {"a": 23, "b": 24}
P = {0: 0.0, 25: 0.25, 50: 0.5, 75: 0.75, 100: 1.0}
NAMES = [f"{s}{p}" for s in SERIES for p in P]


def model(key, dev):
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    M = C.load(MODELS[key][0], dev, "fp32")
    sys.path.insert(0, str(C.PROJECT / "gpt2_coconut_das"))
    import run_das
    run_das.H = M.base_causallm.config.hidden_size  # Exp 22's Rot reads its module-level hidden size
    return M


def pairs(key):
    return R23.load_pairs() if key == "codi" else R27.load_pairs()


def prepared(M, ps):
    with torch.no_grad():
        return [dict(p, item=(it := R.Item(M, p["qQ"])), zQ=it.z0.detach(), zE=R.Item(M, p["qE"]).z0.detach(),
                     cont=M.answer_ids(p["ans_new"])) for p in ps]


def partial_scramble(key, name, exs):
    """C40's full derangement (series seed) applied to the first ceil(p n) examples of a seeded order (nested in p)."""
    series, p = name[0], P[int(name[1:])]
    if p == 0:
        return [dict(e, scram_from=e["idx"], scram_ans=e["ans_new"]) for e in exs]
    full = R40.scramble(exs, SERIES[series])
    order = np.random.default_rng(zlib.crc32(f"c44b-order-{key}-{series}".encode())).permutation(len(exs))
    chosen = set(int(i) for i in order[: math.ceil(p * len(exs))])
    return [full[i] if i in chosen else dict(e, scram_from=e["idx"], scram_ans=e["ans_new"]) for i, e in enumerate(exs)]


def interchange_logits(ex, t, W):
    d = ((ex["zE"][t - 1] - ex["zQ"][t - 1]) @ W.T) @ W
    return ex["item"].target_logits({("th", t): d}, ex["cont"])[0]


def iia(exs, t, W):
    with torch.no_grad():
        return float(np.mean([bool((interchange_logits(e, t, W).argmax(-1) == torch.tensor(e["cont"], device=W.device)).all()) for e in exs]))


def cmd_train(a):
    from run_das import Rot
    key, name = a.model, a.name
    _, t, _ = MODELS[key]
    out = OUT / key
    out.mkdir(parents=True, exist_ok=True)
    M = model(key, DEV)
    tr, dev = pairs(key)
    tr_p, dev_p = prepared(M, tr[: a.limit]), prepared(M, dev[: a.limit])
    tr_p = partial_scramble(key, name, tr_p)
    C.atomic_json(out / f"scramble_{name}.json",  # fixed before training; audited by the validity gates
                  [dict(idx=e["idx"], ans_true=e["ans_new"], scram_from=e["scram_from"], ans_assigned=e["scram_ans"]) for e in tr_p])
    seed = SERIES[name[0]]
    torch.manual_seed(seed)
    rot = Rot([t], RANK).to(DEV)
    opt = torch.optim.Adam(rot.parameters(), lr=LR)
    ce = torch.nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed)
    log = []
    for ep in range(1, (EPOCHS if not a.limit else 1) + 1):
        opt.zero_grad()
        tot = 0.0
        order = rng.permutation(len(tr_p))
        for k, i in enumerate(order):
            ex = tr_p[i]
            loss = ce(interchange_logits(ex, t, rot.W(t)), torch.tensor(ex["cont"], device=DEV)) / ACCUM
            loss.backward()
            tot += float(loss) * ACCUM
            if (k + 1) % ACCUM == 0 or k + 1 == len(order):
                opt.step()
                opt.zero_grad()
            if k % 200 == 0:
                C.log(OUT, f"{key} {name} ep{ep} {k}/{len(order)} loss {tot / (k + 1):.3f}")
        d = iia(dev_p, t, rot.W(t).detach())
        log.append(dict(epoch=ep, train_loss=tot / len(tr_p), dev_iia=d))
        C.log(OUT, f"{key} {name} ep{ep} dev IIA {d:.3f}")
    W = rot.W(t).detach().cpu()  # last epoch kept for every code (Amendment 1)
    info = dict(model=key, name=name, series=name[0], p=P[int(name[1:])], seed=seed, t=t, dev_iia=log[-1]["dev_iia"],
                selected_epoch=len(log), log=log, n_train=len(tr_p), n_dev=len(dev_p),
                n_scrambled=sum(e["idx"] != e["scram_from"] for e in tr_p),
                orth_err=float((W @ W.T - torch.eye(RANK)).abs().max()))
    torch.save(dict(W=W, t=t, info=info), out / f"das_{name}.pt")
    C.atomic_json(out / f"das_{name}.json", info)
    print(json.dumps(log))


def units(key):
    """All stored E1 minimal attacks of the model (C34X's sources) -> list of dicts with uid, qid, split, q, ans_old, delta."""
    if key == "codi":
        return [dict(uid=u["uid"], qid=u["uid"].rsplit("-", 1)[0], split=u["role"], q=u["q"], ans_old=u["ans_old"],
                     delta=np.asarray(u["delta"]).reshape(-1)) for u in R.arm_units("A2")]
    res = C.RESULTS / "llama_das_and_attacks" / "attacks"
    vecs = {}
    for f in glob.glob(str(res / "deltas_*.npz")):
        with np.load(f) as z:
            vecs.update({k: z[k] for k in z.files})
    rows = [r for f in sorted(glob.glob(str(res / "*_s*of*.jsonl"))) for r in R34.jl(f)
            if r.get("eps") is not None and r.get("target", {}).get("full") and r["uid"] in vecs]
    return [dict(uid=r["uid"], qid=r["uid"].rsplit("-", 1)[0], split=r["split"], q=r["qQ"], ans_old=r["ans_old"],
                 delta=vecs[r["uid"]].reshape(-1)) for r in sorted(rows, key=lambda r: r["uid"])]


def gm_questions(arm):
    return {r["qid"] for f in glob.glob(str(C.RESULTS / "matched_controls_main" / f"{arm}_s*of*.jsonl")) for r in R34.jl(f)}


def original(key):
    W, _ = R23.subspace() if key == "codi" else R27.subspace()
    return torch.linalg.qr(W.double().T.cpu())[0]


def cmd_measure(a):
    key = a.model
    name_m, t, arm = MODELS[key]
    out = OUT / key
    subs = {n: torch.linalg.qr(torch.load(out / f"das_{n}.pt", weights_only=False)["W"].double().T)[0]
            for n in NAMES if (out / f"das_{n}.pt").exists()}
    Q0 = original(key)
    gmq = gm_questions(arm)
    U = units(key)[a.shard::a.nshards][: a.limit]
    M = model(key, DEV) if any(u["qid"] in gmq for u in U) else None
    rows = []
    for n, u in enumerate(U):
        d = torch.as_tensor(u["delta"], dtype=F64)
        rec = dict(uid=u["uid"], qid=u["qid"], split=u["split"],
                   f={k: R34.share(B, d) for k, B in subs.items()},
                   overlap={k: float((Q0.T @ B).pow(2).sum()) / RANK for k, B in subs.items()})
        if u["qid"] in gmq:  # C34X's gain model for this question (same generator seed), then C34's construction per subspace
            it = R.Item(M, u["q"])
            F = R34X.ReadoutD(it, t, M.answer_ids(u["ans_old"]), DEV)
            gen = torch.Generator().manual_seed(zlib.crc32(f"c34-gm-{u['qid']}".encode()))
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
                Bp = R34X.complement(B)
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
                        gg = torch.Generator().manual_seed(zlib.crc32(f"c44b-gm-{u['qid']}-{k}-{j}".encode()))
                        Bc = R34.gm_draw(mu, Uu, lam, gg)
                        if Bc is None:
                            continue
                        Bg = Bp @ Bc
                        lam_gm = R34.fd_spectrum(F, Bg)
                        err_max = float((lam_gm / lam_fd).log().abs().max())
                        err_tr = float(abs(np.log(float(lam_gm.sum()) / float(lam_fd.sum()))))
                        if err_max <= R34.ACC_MAX and err_tr <= R34.ACC_TRACE:
                            cell["shares"].append(R34.share(Bg, d))
                            cell["errs"].append(err_max)
                rec["gm"][k] = cell
        rows.append(rec)
        C.log(OUT, f"{key} measure s{a.shard}: {n + 1}/{len(U)}")
    with open(out / f"shares_s{a.shard}of{a.nshards}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "measure"])
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--name", default="a0", choices=NAMES)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (cmd_train if a.cmd == "train" else cmd_measure)(a)


if __name__ == "__main__":
    main()
