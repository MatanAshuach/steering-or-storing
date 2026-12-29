"""Llama-3.2-1B Coconut: complement, max-gain and random routes, and the search-effort check.

  python run_llama_routes.py --part routes|effort [--shard i --nshards n] [--limit N]
Outputs: results/llama_routes/{part}_s{i}of{n}.jsonl
"""
import argparse
import json
import os
import sys
import zlib
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
CYBER = HERE.parent
sys.path[:0] = [str(CYBER / "search_effort"), str(CYBER / "readout_jacobian")]
import run_search_effort as C51  # noqa: E402  (stored_rows, rebuild_gm; imports run_matched_controls as X)
import readout_tools as R31  # noqa: E402  (top_subspace, unchanged)
from run_search_effort import R, R32, R34, X, pgd_min_norm  # noqa: E402

C = R.C
F64 = torch.float64
OUT = Path(os.environ.get("C53_OUT", C.RESULTS / "llama_routes"))
STEPS = [20, 60, 120]


def seeded(name):
    return torch.Generator().manual_seed(zlib.crc32(name.encode()))


def search(it, B, cont, zt, t, steps, ans, dev):
    """run_matched_controls.route with a step count: confirmed eps (None on failure), PGD steps used, relative norm."""
    Bf = B.float().to(dev)
    ref = {("th", t): torch.zeros(Bf.shape[1], device=dev)}
    ref[("th", t)][0] = zt.norm()
    res = pgd_min_norm(R32.Sub(it, Bf), [("th", t)], cont, steps=steps, ref=ref)
    out = dict(eps=res["eps"], pgd_steps=res["steps"])
    if res["eps"] is not None:
        d = B @ res["delta"][("th", t)].double().cpu()
        with torch.no_grad():
            ok = it.generate({("th", t): d.float()})[0] == ans
        if ok:
            out["rel_norm"] = float(d.norm() / zt.norm())
        else:
            out["eps"] = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["routes", "effort"], required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    M, t, Q16, dev, units = X.arm_setup("L1")
    units = dict(units)
    H = Q16.shape[0]
    Bp = X.complement(Q16)
    rows = []
    todo = C51.stored_rows("L1")[: a.limit][a.shard::a.nshards]
    for n, srec in enumerate(todo):
        q = srec["qid"]
        u1 = units[q]["E1"]
        it = R.Item(M, u1["q"])
        zt = it.z0[t - 1].float()
        F = X.ReadoutD(it, t, M.answer_ids(u1["ans_old"]), dev)
        cont = M.answer_ids(u1["ans_new"])
        rec = dict(qid=q, uid=u1["uid"], split=q.split("-")[0],
                   stored=dict(das=srec["routes"]["das"]["eps"], gm16=srec["routes"]["gm16"]["eps"], free=srec.get("eps_free")))
        if a.part == "routes":
            V, _ = R31.top_subspace(F, seeded(f"c53-jtop-{q}"))
            B = {"perp": Bp, "jtop": torch.linalg.qr(V.double())[0],
                 "rand16": torch.linalg.qr(torch.randn(H, 16, generator=seeded(f"c53-rand-{q}"), dtype=F64))[0]}
            rec["jtop_code_overlap"] = float((B["jtop"].T @ Q16).pow(2).sum()) / 16
            rec["routes"] = {name: search(it, Bs, cont, zt, t, 20, u1["ans_new"], dev) for name, Bs in B.items()}
        else:
            k = next(g["k"] for g in srec["gm"] if g.get("accepted"))
            B = C51.rebuild_gm(F, Q16, Bp, q, k)
            rec.update(k_gm=k, rebuilt=B is not None)
            if B is not None:
                lam_fd = R34.fd_spectrum(F, Q16)
                lam_gm = R34.fd_spectrum(F, B)
                rec.update(err_max=float((lam_gm / lam_fd).log().abs().max()), code_err=float((Q16.T @ B).abs().max()),
                           orth_err=float((B.T @ B - torch.eye(16, dtype=F64)).abs().max()))
                rec["stored"].update(err_max=srec["gm"][k]["err_max"], code_err=srec["gm"][k]["code_err"])
                rec["routes"] = {f"{name}_k{s}": search(it, Bs, cont, zt, t, s, u1["ans_new"], dev)
                                 for s in STEPS for name, Bs in (("das", Q16), ("gm16", B))}
        rows.append(rec)
        C.log(OUT, f"{a.part} s{a.shard}: {n + 1}/{len(todo)}")
    with open(OUT / f"{a.part}_s{a.shard}of{a.nshards}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
