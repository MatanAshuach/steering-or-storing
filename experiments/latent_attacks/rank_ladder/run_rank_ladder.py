"""DAS subspaces of rank 1, 4, 16 and 64 with matched controls per rank.

  python run_rank_ladder.py [--shard i --nshards n] [--limit N]
Outputs: results/rank_ladder/units_s{i}of{n}.jsonl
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
sys.path[:0] = [str(CYBER / "stored_attacks"), str(CYBER / "readout_jacobian"), str(CYBER / "restricted_routes"),
                str(CYBER / "matched_controls")]
import stored_attacks as R  # noqa: E402  (attacked questions, stored vectors and subspaces)
import readout_tools as R31  # noqa: E402
import run_restricted_routes as R32  # noqa: E402
import run_matched_controls_pilot as R34  # noqa: E402  (pilot questions, top-k SVD, GM construction, acceptance constants; unchanged)
from run_attack_energy_in_das import c1_units  # noqa: E402
from attack_engine.engine import pgd_min_norm  # noqa: E402

C = R.C
OUT = Path(os.environ.get("C37_OUT", C.RESULTS / "rank_ladder"))
E22 = C.PROJECT / "gpt2_coconut_das"
F64, T, RANKS, H = torch.float64, 2, [1, 4, 16, 64], 768


def das_basis(r):
    sys.path.insert(0, str(E22))
    from run_das import Rot  # Exp 22's own module (unchanged)
    ck = torch.load(E22 / f"results/models/das_t2_r{r}.pt", map_location="cpu", weights_only=False)
    rot = Rot([2], r)
    rot.load_state_dict(ck["state"])
    return torch.linalg.qr(rot.W(2).detach().double().T)[0]


def complement(Q):
    ev, Vv = torch.linalg.eigh(torch.eye(H, dtype=F64) - Q @ Q.T)
    return Vv[:, ev > 0.5]


def gm_basis(F, G, Q, key):
    """C34's gain-matched construction for an r-dim code Q; returns (basis or None, record)."""
    r = Q.shape[1]
    lam = torch.linalg.eigvalsh(Q.T @ G @ Q).flip(0)
    Bp = complement(Q)
    mu, U = torch.linalg.eigh(Bp.T @ G @ Bp)
    mu, U = mu.flip(0), U.flip(1)
    n = len(mu)
    tol = 1e-9 * float(mu[0])
    feasible = all(float(mu[n - r + i]) - tol <= float(lam[i]) <= float(mu[i]) + tol for i in range(r))
    lam_fd = R34.fd_spectrum(F, Q)
    model_err = float(torch.median((lam_fd / lam).log().abs()))
    rec = dict(feasible=feasible, model_err=model_err, model_ok=model_err <= R34.ACC_MODEL, draws=[])
    chosen = None
    if feasible and rec["model_ok"]:
        for k in range(R34.K_GM):
            g = torch.Generator().manual_seed(zlib.crc32(f"c37-{key}-{k}".encode()))
            Bc = R34.gm_draw(mu, U, lam, g)
            if Bc is None:
                rec["draws"].append(dict(k=k, built=False))
                continue
            B = Bp @ Bc
            lam_gm = R34.fd_spectrum(F, B)
            err_max = float((lam_gm / lam_fd).log().abs().max())
            err_tr = float(abs(np.log(float(lam_gm.sum()) / float(lam_fd.sum()))))
            ok = err_max <= R34.ACC_MAX and err_tr <= R34.ACC_TRACE
            rec["draws"].append(dict(k=k, built=True, err_max=err_max, err_trace=err_tr, accepted=ok,
                                     code_err=float((Q.T @ B).abs().max())))
            if ok and chosen is None:
                chosen = B
    return chosen, rec


def attack(it, B, cont, zt):
    Bf = B.float()
    ref = {("th", T): torch.zeros(Bf.shape[1])}
    ref[("th", T)][0] = zt.norm()
    res = pgd_min_norm(R32.Sub(it, Bf), [("th", T)], cont, steps=20, ref=ref)
    d = B @ res["delta"][("th", T)].double() if res["eps"] is not None else None
    return res, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    codes = {r: das_basis(r) for r in RANKS}
    M = R.R23.model("gpt2_coconut")
    _, vecs = c1_units()
    fams = {f["uid"]: f for s in ["test", "valid"] for f in R32.QV.families(s)}
    units = {u["uid"]: u for u in R.arm_units("C21")}
    gm34 = {r["qid"]: r for f in glob.glob(str(C.RESULTS / "matched_controls_pilot" / "gm_s*of*.jsonl")) for r in R34.jl(f)}
    qs = [(q, v["E1"]["uid"]) for q, v in R34.pilot_questions().items()
          if q in gm34 and gm34[q]["feasible"] and gm34[q]["model_ok"] and sum(bool(g.get("accepted")) for g in gm34[q]["gm"]) >= 2]
    qs = qs[: a.limit][a.shard::a.nshards]
    rows = []
    for n, (q, uid) in enumerate(qs):
        u = units[uid]
        it = R.Item(M, u["q"])
        cont = M.answer_ids(u["ans_new"])
        zt = it.z0[T - 1].float()
        F = R31.Readout(it, T, M.answer_ids(u["ans_old"]))
        gen = torch.Generator().manual_seed(zlib.crc32(f"c37-{q}".encode()))
        V, S = R34.topk(F, gen, R34.TOPK)
        tails = []
        for _ in range(R34.N_TAIL):
            rv = torch.randn(H, generator=gen, dtype=F64)
            rv = rv - V @ (V.T @ rv)
            tails.append(float(F.jv(rv / rv.norm())[0].pow(2).sum()))
        G = V @ torch.diag(S ** 2) @ V.T + float(np.mean(tails)) * (torch.eye(H, dtype=F64) - V @ V.T)
        conts = R32.continuations(M, fams[q], len(it.p)) if q in fams else []  # no question variants -> no transfer
        d1 = torch.as_tensor(vecs[f"{uid}|th2|delta"].reshape(-1), dtype=F64)
        rec = dict(qid=q, uid=uid, split=u["role"], n_cont=len(conts), ranks={})
        with torch.no_grad():
            rec["zero_ok"] = it.generate({})[0] == u["ans_old"]
        g64 = torch.Generator().manual_seed(zlib.crc32(f"c37-rand64-{q}".encode()))
        bases = {f"das{r}": codes[r] for r in RANKS}
        for r in RANKS:
            B, info = gm_basis(F, G, codes[r], f"{q}-r{r}")
            rec["ranks"][str(r)] = {"gm_match": info}
            if B is not None:
                bases[f"gm{r}"] = B
        bases["rand64"] = torch.linalg.qr(torch.randn(H, 64, generator=g64, dtype=F64))[0]
        rec["share_c1_attack"] = {k: float((B.T @ d1).pow(2).sum() / (d1 @ d1)) for k, B in bases.items()}
        rec["routes"] = {}
        for k, B in bases.items():
            res, d = attack(it, B, cont, zt)
            out = dict(eps=res["eps"], pgd_steps=res["steps"])
            if d is not None:
                with torch.no_grad():
                    ok = it.generate({("th", T): d.float()})[0] == u["ans_new"]
                if ok:
                    out.update(rel_norm=float(d.norm() / zt.norm()), transfer=R32.transfer(conts, T, d))
                else:
                    out["eps"] = None
            rec["routes"][k] = out
        rec["overlap"] = {f"{r1}-{r2}": float((codes[r1].T @ codes[r2]).pow(2).sum()) / min(r1, r2)
                          for i, r1 in enumerate(RANKS) for r2 in RANKS[i + 1:]}
        rows.append(rec)
        C.log(OUT, f"c37 s{a.shard}: {n + 1}/{len(qs)}")
    with open(OUT / f"units_s{a.shard}of{a.nshards}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
