"""Partially scrambled-target DAS subspaces for GPT-2 Coconut and the attacks' energy shares in them.

  python run_scrambled_target_das.py train   --name a25|a50|a75|b25|b50|b75   [--limit N]      (GPU recommended)
  python run_scrambled_target_das.py measure [--shard i --nshards n] [--limit N]               (CPU; gain-matched controls)
Outputs: results/scrambled_target_das/
"""
import argparse
import json
import math
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "das_seeds_and_scrambled"))
import run_das_seeds_and_scrambled as R40  # noqa: E402  (C40's training loop, subspace loading and measurement pieces; file unchanged)

C, R, R31, R34 = R40.C, R40.R, R40.R31, R40.R34
OUT = Path(os.environ.get("C44_OUT", C.RESULTS / "scrambled_target_das"))
C40_OUT = C.RESULTS / "das_seeds_and_scrambled"
F64, T, RANK = R40.F64, R40.T, R40.RANK
SERIES = {"a": 23, "b": 24}  # series -> C40 derangement seed (scram / scram2) and training seed
NEW = {f"{s}{int(p * 100)}": (s, p) for s in SERIES for p in (0.25, 0.5, 0.75)}


def partial_scramble(name):
    """A scramble function for C40's cmd_train: the series' full derangement applied to the first ceil(p n) examples
    of a seeded order (nested across p within a series); the others keep their own target."""
    series, p = NEW[name]

    def fn(exs, seed):
        assert seed == SERIES[series]
        full = R40._scramble_c40(exs, seed)
        order = np.random.default_rng(zlib.crc32(f"c44-order-{series}".encode())).permutation(len(exs))
        chosen = set(int(i) for i in order[: math.ceil(p * len(exs))])
        return [full[i] if i in chosen else dict(e, scram_from=e["idx"], scram_ans=e["ans_new"]) for i, e in enumerate(exs)]
    return fn


def cmd_train(a):
    series, p = NEW[a.name]
    R40._scramble_c40 = getattr(R40, "_scramble_c40", R40.scramble)
    R40.scramble = partial_scramble(a.name)
    R40.SEEDS[a.name] = SERIES[series]
    R40.SCRAMBLED.add(a.name)  # C40 keeps the last epoch for scrambled runs
    R40.OUT = OUT
    R40.cmd_train(a)
    m = json.load(open(OUT / f"scramble_{a.name}.json"))
    info = json.load(open(OUT / f"das_{a.name}.json"))
    info.update(series=series, p=p, n_scrambled=sum(e["idx"] != e["scram_from"] for e in m))
    C.atomic_json(OUT / f"das_{a.name}.json", info)


def load_sub(name):
    if name == "orig":
        return R40.load_sub("orig")
    ck = torch.load(OUT / f"das_{name}.pt", weights_only=False)
    return torch.linalg.qr(ck["W"].double().T)[0]


def cmd_measure(a):
    """C40's measurement for the new subspaces (energy shares; gain-matched controls on the C34-pilot questions).
    The top-k readout model uses C40's generator seeds, so it is identical to C40's for every question."""
    subs = {n: load_sub(n) for n in ["orig", *NEW] if n == "orig" or (OUT / f"das_{n}.pt").exists()}
    Q0 = subs["orig"]
    U = list(R.arm_units("C21"))
    pilot = R34.pilot_questions()
    M = R.R23.model("gpt2_coconut")
    todo = U[a.shard::a.nshards][: a.limit]
    out = []
    for n, u in enumerate(todo):
        q = u["uid"].rsplit("-", 1)[0]
        d = torch.as_tensor(u["delta"], dtype=F64)
        rec = dict(uid=u["uid"], qid=q, split=u["role"], kind="E1",
                   f={k: float((B.T @ d).pow(2).sum() / (d @ d)) for k, B in subs.items()},
                   overlap={k: float((Q0.T @ B).pow(2).sum()) / RANK for k, B in subs.items() if k != "orig"})
        if q in pilot:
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
                if k == "orig":
                    continue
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
    ap.add_argument("--name", default="a25", choices=sorted(NEW))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (cmd_train if a.cmd == "train" else cmd_measure)(a)


if __name__ == "__main__":
    main()
