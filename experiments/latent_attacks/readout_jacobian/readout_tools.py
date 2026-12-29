"""Readout-Jacobian utilities (Readout, top_subspace: randomized top singular vectors), imported by later experiments.

  python readout_tools.py --arm C21|A2 [--shard i --nshards n] [--limit N]
Outputs: results/readout_jacobian/units_{arm}_s{i}of{n}.jsonl and bases_{arm}_s{i}of{n}.npz (V16 per unit, for C32)
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CYBER = HERE.parent
sys.path[:0] = [str(CYBER / "stored_attacks")]
import stored_attacks as R  # noqa: E402  (attacked questions, stored vectors and subspaces)
from attack_engine.engine import K, LR  # noqa: E402

C = R.C
OUT = Path(os.environ.get("C31_OUT", C.RESULTS / "readout_jacobian"))
E14 = C.PROJECT / "input_edits/data"
F64 = torch.float64
TOP, PROBES, POWER, FD = 16, 24, 2, 1e-3


class Readout:
    """f(v): final-layer hidden states at the positions predicting the clean answer, v added to thought t (propagate)."""

    def __init__(self, it, t, cont):
        self.it, self.t, self.cont = it, t, cont
        self.h = FD * float(it.z0[t - 1].float().norm())
        self.tail = it.M.embedding(torch.tensor([cont[:-1]], dtype=torch.long))

    def __call__(self, v):
        emb, th = self.it.full_emb({("th", self.t): v})
        x = torch.cat([emb, self.tail.to(emb)], 1)
        hs = self.it.M.base_causallm(inputs_embeds=x, output_hidden_states=True).hidden_states[-1]
        return hs[0, self.it.e: self.it.e + len(self.cont)].float().reshape(-1), th

    @torch.no_grad()
    def jv(self, u):
        """(J u, (dz_6/dz_t) u) by central finite differences."""
        u = u.float()
        fp, tp = self(self.h * u)
        fm, tm = self(-self.h * u)
        return ((fp - fm) / (2 * self.h)).double(), ((tp[K - 1] - tm[K - 1]).float() / (2 * self.h)).double()

    def jtw(self, w):
        x = torch.zeros(self.it.z0.shape[1], requires_grad=True)
        f, _ = self(x)
        return torch.autograd.grad(f, x, grad_outputs=w.float())[0].double()


def top_subspace(F, gen):
    """Randomized subspace iteration (Halko et al. 2011) for the top right singular vectors of J."""
    H = F.it.z0.shape[1]
    Om = torch.randn(H, PROBES, generator=gen, dtype=F64)
    Q = torch.linalg.qr(torch.stack([F.jv(Om[:, i])[0] for i in range(PROBES)], 1))[0]
    for _ in range(POWER):
        Z = torch.linalg.qr(torch.stack([F.jtw(Q[:, i]) for i in range(PROBES)], 1))[0]
        Q = torch.linalg.qr(torch.stack([F.jv(Z[:, i])[0] for i in range(PROBES)], 1))[0]
    Bt = torch.stack([F.jtw(Q[:, i]) for i in range(PROBES)], 1)  # J^T Q  [H, PROBES]
    _, S, Vh = torch.linalg.svd(Bt.T, full_matrices=False)
    return Vh[:TOP].T, S


def margin(it, t, v, cont_t, cont_c):
    lp = []
    for cont in (cont_t, cont_c):
        lg, _ = it.target_logits({("th", t): v.float()}, cont)
        lp.append(float(torch.log_softmax(lg, -1).gather(1, torch.tensor(cont).view(-1, 1)).sum()))
    return lp[0] - lp[1]


@torch.no_grad()
def path_gen(it, t, v, mode):
    """Greedy answer when only some paths see the perturbation (path decomposition)."""
    z0 = it.z0
    if mode == "direct":
        th = z0.clone()
        th[t - 1] = z0[t - 1] + v.to(z0)
    else:
        th = it.thoughts({("th", t): v.float()})[0].clone()
        if mode == "prop":
            th[t - 1] = z0[t - 1]
    emb = it.emb0.clone()
    emb[0, it.lat] = th.to(emb)
    return it.M.readout_generate(it.p, emb, LR.prefix_cache(it.M, emb, it.e))


def unit_vec(x):
    return x / x.norm()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["C21", "A2"], required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    W, t = R.arm_subspace(a.arm)
    Q16 = torch.linalg.qr(W.double().T.cpu())[0]
    P = Q16 @ Q16.T
    M = R.R23.model("gpt2_coconut" if a.arm == "C21" else "codi_gpt2")
    edits = {s: {r["idx"]: r for r in json.load(open(E14 / f"edits_{s}.json"))} for s in ["test", "valid"]}
    U = R.arm_units(a.arm)[a.shard::a.nshards][: a.limit]
    rows, bases = [], {}
    for n, u in enumerate(U):
        split, idx = u["role"], int(u["uid"].split("-")[1])
        e1 = edits[split][idx]["edits"]["E1"]
        it = R.Item(M, u["q"])
        cont_c, cont_t = M.answer_ids(u["ans_old"]), M.answer_ids(u["ans_new"])
        F = Readout(it, t, cont_c)
        gen = torch.Generator().manual_seed(u["seed"] + 31)
        d = torch.as_tensor(u["delta"], dtype=F64)
        dpar, dperp = P @ d, d - P @ d
        with torch.no_grad():
            zQ = it.z0[t - 1].double()
            c1 = P @ (R.Item(M, e1["question"]).z0[t - 1].double() - zQ)
            rp = torch.randn(d.shape[0], generator=gen, dtype=F64)
            rw = torch.randn(16, generator=gen, dtype=F64)
            dirs = {"delta": unit_vec(d), "par": unit_vec(dpar), "perp": unit_vec(dperp), "c1": unit_vec(c1),
                    "rand_perp": unit_vec(rp - P @ rp), "rand_par": unit_vec(Q16 @ rw)}
            pred0 = it.generate({})[0]
            pred_full = it.generate({("th", t): d.float()})[0]
        V, S = top_subspace(F, gen)
        rec = dict(uid=u["uid"], split=split, ans_old=u["ans_old"], ans_v1=u["ans_new"], norm_delta=float(d.norm()),
                   norm_c1=float(c1.norm()), norm_zt=float(zQ.norm()), f_P=float(dpar @ dpar / (d @ d)),
                   sigma=S.tolist(), overlap_code=float((V.T @ Q16).pow(2).sum()) / 16,
                   gates=dict(zero_ok=pred0 == u["ans_old"], full_ok=pred_full == u["ans_new"],
                              decomp_err=float((dpar + dperp - d).norm() / d.norm())))
        uu, ww = unit_vec(torch.randn(d.shape[0], generator=gen, dtype=F64)), None
        Ju, _ = F.jv(uu)
        ww = unit_vec(torch.randn(Ju.shape[0], generator=gen, dtype=F64))
        rec["gates"]["adjoint_err"] = float(abs(ww @ Ju - F.jtw(ww) @ uu) / (Ju.norm() * ww.norm()))
        rec["gates"]["sv_rel_err"] = [abs(float(F.jv(V[:, i])[0].norm()) - float(S[i])) / float(S[i]) for i in range(TOP)]
        with torch.no_grad():
            f0, _ = F(torch.zeros(d.shape[0]))
            m0 = margin(it, t, torch.zeros(d.shape[0]), cont_t, cont_c)
            meas = {}
            for k, v in dirs.items():
                Jv, Lv = F.jv(v)
                fr, _ = F((float(d.norm()) * v).float())
                meas[k] = dict(E16=float((V.T @ v).pow(2).sum()), G=float(Jv.norm()), L=float(Lv.norm()),
                               R=float((fr - f0).norm()), dm=margin(it, t, float(d.norm()) * v, cont_t, cont_c) - m0)
            rec["dirs"] = meas
            rec["norm_f0"], rec["norm_z6"] = float(f0.norm()), float(it.z0[K - 1].float().norm())
            rec["paths"] = {src: {mode: path_gen(it, t, v, mode) for mode in ["full", "direct", "prop"]}
                            for src, v in [("delta", d), ("c1", c1)]}
        rows.append(rec)
        bases[u["uid"]] = V.float().numpy()
        if n % 10 == 0:
            C.log(OUT, f"{a.arm} s{a.shard}: {n + 1}/{len(U)}")
    tag = f"{a.arm}_s{a.shard}of{a.nshards}"
    np.savez(OUT / f"bases_{tag}.npz", **bases)
    with open(OUT / f"units_{tag}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
