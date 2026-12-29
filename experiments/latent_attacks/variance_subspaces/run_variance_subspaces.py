"""Principal axes and value-change axes at the DAS thought, and the attacks' energy shares with their own matched
controls.

  python run_variance_subspaces.py geometry --model gpt2|codi|llama [--limit N]
  python run_variance_subspaces.py measure  --model gpt2|codi|llama [--shard i --nshards n] [--limit N]
Env: C47_DEVICE (default cpu), C47_OUT. Outputs: results/variance_subspaces/<model>/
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
sys.path.insert(0, str(HERE.parent / "scrambled_target_das"))
import run_scrambled_target_das_codi_llama as R44B  # noqa: E402  (units, gm_questions, original codes; through it C40, C34X, C27, C23)

R40, R34X, R27, R, R34, C, R23 = R44B.R40, R44B.R34X, R44B.R27, R44B.R, R44B.R34, R44B.C, R44B.R23
OUT = Path(os.environ.get("C47_OUT", C.RESULTS / "variance_subspaces"))
DEV = os.environ.get("C47_DEVICE", "cpu")
F64, RANK = torch.float64, 16
MODELS = {"gpt2": ("gpt2_coconut", 2, "C21"), "codi": ("codi_gpt2", 5, "A2"), "llama": ("llama_coconut", 1, "L1")}
NAMES = ["pca_z", "pca_d"]


def model(key):
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    return C.load(MODELS[key][0], DEV, "fp32")


def train_pairs(key):
    if key == "gpt2":
        return R40.split_pairs(R40.train_pairs())[0]
    return (R23.load_pairs() if key == "codi" else R27.load_pairs())[0]


def code_basis(key):
    return R40.load_sub("orig") if key == "gpt2" else R44B.original(key)


def cmd_geometry(a):
    key = a.model
    _, t, _ = MODELS[key]
    out = OUT / key
    out.mkdir(parents=True, exist_ok=True)
    Q0 = code_basis(key)  # before the model is loaded: Exp 22's loader reads module-level sizes
    M = model(key)
    ps = train_pairs(key)[: a.limit]
    zq, dz, seen = [], [], set()
    with torch.no_grad():
        for n, p in enumerate(ps):
            q = R.Item(M, p["qQ"]).z0[t - 1].double().cpu()
            e = R.Item(M, p["qE"]).z0[t - 1].double().cpu()
            dz.append(e - q)
            if p["idx"] not in seen:
                seen.add(p["idx"])
                zq.append(q)
            if n % 200 == 0:
                C.log(OUT, f"{key} geometry {n}/{len(ps)}")
    Z, D = torch.stack(zq), torch.stack(dz)
    Sz = torch.cov(Z.T)
    Sd = D.T @ D / len(D)
    out_b, info = {}, {"model": key, "t": t, "n_pairs": len(ps), "n_questions": len(zq)}
    for name, Sm in [("pca_z", Sz), ("pca_d", Sd)]:
        ev, V = torch.linalg.eigh((Sm + Sm.T) / 2)
        ev, V = ev.flip(0), V.flip(1)
        B = V[:, :RANK].contiguous()
        out_b[name] = B
        info[name] = {"explained_top16": float(ev[:RANK].sum() / ev.sum()), "overlap_with_code": float((Q0.T @ B).pow(2).sum()) / RANK,
                      "code_explained": float(torch.trace(Q0.T @ Sm @ Q0) / ev.sum())}
    torch.save(out_b, out / "pca_bases.pt")
    C.atomic_json(out / "geometry.json", info)
    print(json.dumps(info, indent=1))


def units(key):
    if key == "llama":
        return R44B.units("llama")
    return [dict(uid=u["uid"], qid=u["uid"].rsplit("-", 1)[0], split=u["role"], q=u["q"], ans_old=u["ans_old"],
                 delta=np.asarray(u["delta"]).reshape(-1)) for u in R.arm_units(MODELS[key][2])]


def cmd_measure(a):
    key = a.model
    _, t, arm = MODELS[key]
    out = OUT / key
    subs = {k: v.double() for k, v in torch.load(out / "pca_bases.pt").items()}
    Q0 = code_basis(key)
    gmq = R44B.gm_questions(arm)
    U = units(key)[a.shard::a.nshards][: a.limit]
    M = model(key) if any(u["qid"] in gmq for u in U) else None
    rows = []
    for n, u in enumerate(U):
        d = torch.as_tensor(u["delta"], dtype=F64)
        rec = dict(uid=u["uid"], qid=u["qid"], split=u["split"], f_code=R34.share(Q0, d), f={k: R34.share(B, d) for k, B in subs.items()})
        if u["qid"] in gmq:  # C34X's gain model for this question (same generator seed), C34's construction per candidate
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
                cell = dict(feasible=feas, model_err=m_err, model_ok=m_err <= R34.ACC_MODEL, shares=[], errs=[],
                            gain_trace=float(lam_fd.sum()))
                if feas and cell["model_ok"]:
                    for j in range(int(os.environ.get("C47_KGM", R34.K_GM))):  # Amendment 1: 16 for GPT-2
                        gg = torch.Generator().manual_seed(zlib.crc32(f"c47-gm-{u['qid']}-{k}-{j}".encode()))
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
    ap.add_argument("cmd", choices=["geometry", "measure"])
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (cmd_geometry if a.cmd == "geometry" else cmd_measure)(a)


if __name__ == "__main__":
    main()
