"""DAS route against the matched-control route at 20, 60 and 120 PGD steps per budget.

  python run_search_effort.py --arm C21|A2 [--shard i --nshards n] [--limit N]
Outputs: results/search_effort/{arm}_s{i}of{n}.jsonl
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
sys.path[:0] = [str(CYBER / "matched_controls")]
import run_matched_controls as X  # noqa: E402  (arm_setup, ReadoutD, complement; unchanged)
from run_matched_controls import R, R32, R34, pgd_min_norm  # noqa: E402

C = R.C
F64 = torch.float64
OUT = Path(os.environ.get("C51_OUT", C.RESULTS / "search_effort"))
C34X = C.RESULTS / "matched_controls_main"
STEPS = [20, 60, 120]


def jl(pattern):
    return [json.loads(l) for f in sorted(glob.glob(str(pattern))) for l in open(f)]


def stored_rows(arm):
    """C34x records of the questions of the restricted-search figure: included under the registered rules, with route records."""
    rows = [r for r in jl(C34X / f"{arm}_s*of*.jsonl")
            if r["feasible"] and r["model_ok"] and sum(bool(g.get("accepted")) for g in r["gm"]) >= 2 and "routes" in r]
    return sorted(rows, key=lambda r: r["qid"])


def rebuild_gm(F, Q16, Bp, q, k):
    """C34x's construction up to the k-th gain-matched draw, with its seeds (run_matched_controls.main, unchanged order)."""
    H = Q16.shape[0]
    gen = torch.Generator().manual_seed(zlib.crc32(f"c34-gm-{q}".encode()))
    V, S = R34.topk(F, gen, R34.TOPK)
    tails = []
    for _ in range(R34.N_TAIL):
        r = torch.randn(H, generator=gen, dtype=F64)
        r = r - V @ (V.T @ r)
        tails.append(float(F.jv(r / r.norm())[0].pow(2).sum()))
    tau2 = float(np.mean(tails))
    G = V @ torch.diag(S ** 2) @ V.T + tau2 * (torch.eye(H, dtype=F64) - V @ V.T)
    lam = torch.linalg.eigvalsh(Q16.T @ G @ Q16).flip(0)
    mu, U = torch.linalg.eigh(Bp.T @ G @ Bp)
    mu, U = mu.flip(0), U.flip(1)
    g = torch.Generator().manual_seed(zlib.crc32(f"c34-gm-{q}-{k}".encode()))
    Bc = R34.gm_draw(mu, U, lam, g)
    return None if Bc is None else Bp @ Bc


def search(it, B, cont, zt, t, steps, ans):
    """X.route with a step count: confirmed eps (None on failure), PGD steps used, relative norm."""
    Bf = B.float()
    ref = {("th", t): torch.zeros(Bf.shape[1])}
    ref[("th", t)][0] = zt.norm()
    res = pgd_min_norm(R32.Sub(it, Bf), [("th", t)], cont, steps=steps, ref=ref)
    out = dict(eps=res["eps"], pgd_steps=res["steps"])
    if res["eps"] is not None:
        d = B @ res["delta"][("th", t)].double()
        with torch.no_grad():
            ok = it.generate({("th", t): d.float()})[0] == ans
        if ok:
            out["rel_norm"] = float(d.norm() / zt.norm())
        else:
            out["eps"] = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["C21", "A2"], required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    M, t, Q16, dev, units = X.arm_setup(a.arm)
    units = dict(units)
    Bp = X.complement(Q16)
    rows = []
    todo = stored_rows(a.arm)[: a.limit][a.shard::a.nshards]
    for n, srec in enumerate(todo):
        q = srec["qid"]
        u1 = units[q]["E1"]
        it = R.Item(M, u1["q"])
        zt = it.z0[t - 1].float()
        F = X.ReadoutD(it, t, M.answer_ids(u1["ans_old"]), dev)
        k = next(g["k"] for g in srec["gm"] if g.get("accepted"))
        B = rebuild_gm(F, Q16, Bp, q, k)
        rec = dict(qid=q, uid=u1["uid"], split=q.split("-")[0], k_gm=k, rebuilt=B is not None)
        if B is not None:
            lam_fd = R34.fd_spectrum(F, Q16)
            lam_gm = R34.fd_spectrum(F, B)
            rec.update(err_max=float((lam_gm / lam_fd).log().abs().max()),
                       code_err=float((Q16.T @ B).abs().max()), orth_err=float((B.T @ B - torch.eye(16, dtype=F64)).abs().max()),
                       stored=dict(err_max=srec["gm"][k]["err_max"], code_err=srec["gm"][k]["code_err"],
                                   gm16_eps_k20=srec["routes"]["gm16"]["eps"]))
            cont = M.answer_ids(u1["ans_new"])
            rec["routes"] = {f"{name}_k{s}": search(it, Bs, cont, zt, t, s, u1["ans_new"])
                             for s in STEPS for name, Bs in (("das", Q16), ("gm16", B))}
        rows.append(rec)
        C.log(OUT, f"{a.arm} s{a.shard}: {n + 1}/{len(todo)}")
    with open(OUT / f"{a.arm}_s{a.shard}of{a.nshards}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
