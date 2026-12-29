"""Sensitivity-matched control subspaces and restricted routes on held-out questions for the three models (main run).

  python run_matched_controls.py --arm C21|A2|L1 [--shard i --nshards n] [--limit N] (L1 on CUDA: C27_DEVICE)
Outputs: results/matched_controls_main/{arm}_s{i}of{n}.jsonl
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
sys.path[:0] = [str(CYBER / "stored_attacks"), str(CYBER / "restricted_routes"), str(HERE)]
import stored_attacks as R  # noqa: E402  (attacked questions, stored vectors and subspaces)
import run_restricted_routes as R32  # noqa: E402  (Sub, continuations, transfer, QV)
import run_matched_controls_pilot as R34  # noqa: E402  (pilot questions, topk, fd_spectrum, gm_draw, constants; unchanged)
from run_attack_energy_in_das import c1_units  # noqa: E402
from attack_engine.engine import pgd_min_norm  # noqa: E402

C = R.C
OUT = Path(os.environ.get("C34X_OUT", C.RESULTS / "matched_controls_main"))
F64 = torch.float64
N_UNITS = {"C21": None, "A2": 60, "L1": 60}


class ReadoutD:
    """C31's readout map (final-layer states at the clean answer positions), device-aware; I/O vectors stay on CPU."""

    def __init__(self, it, t, cont, dev):
        self.it, self.t, self.cont, self.dev = it, t, cont, dev
        self.h = 1e-3 * float(it.z0[t - 1].float().norm())
        self.tail = it.M.embedding(torch.tensor([cont[:-1]], dtype=torch.long, device=dev))

    def __call__(self, v):
        emb, th = self.it.full_emb({("th", self.t): v})
        x = torch.cat([emb, self.tail.to(emb)], 1)
        hs = self.it.M.base_causallm(inputs_embeds=x, output_hidden_states=True).hidden_states[-1]
        return hs[0, self.it.e: self.it.e + len(self.cont)].float().reshape(-1), th

    @torch.no_grad()
    def jv(self, u):
        u = u.float().to(self.dev)
        fp, _ = self(self.h * u)
        fm, _ = self(-self.h * u)
        return ((fp - fm) / (2 * self.h)).double().cpu(), None

    def jtw(self, w):
        x = torch.zeros(self.it.z0.shape[1], device=self.dev, requires_grad=True)
        f, _ = self(x)
        return torch.autograd.grad(f, x, grad_outputs=w.float().to(self.dev))[0].double().cpu()


def complement(Q):
    ev, V = torch.linalg.eigh(torch.eye(Q.shape[0], dtype=F64) - Q @ Q.T)
    return V[:, ev > 0.5]


def arm_setup(arm):
    """-> model, t, Q16, device, list of (qid, {"E1": unit, "E2": unit or None})."""
    if arm == "L1":
        sys.path.insert(0, str(CYBER / "llama_das_and_attacks"))
        import run_llama_das_and_attacks as R27  # C27's model() and subspace(), unchanged
        M, _ = R27.model()
        W, t = R27.subspace()
        dev = R27.DEV
        res = C.RESULTS / "llama_das_and_attacks" / "attacks"
        vecs = {}
        for f in glob.glob(str(res / "deltas_*.npz")):
            with np.load(f) as z:
                vecs.update({k: z[k] for k in z.files})
        rows = [r for f in sorted(glob.glob(str(res / "*_s*of*.jsonl"))) for r in R34.jl(f)
                if r.get("eps") is not None and r.get("target", {}).get("full") and r["uid"] in vecs]
        rows = sorted(rows, key=lambda r: r["uid"])
        rng = np.random.default_rng(zlib.crc32(b"c34x-L1"))
        rows = [rows[i] for i in rng.permutation(len(rows))][: N_UNITS[arm]]
        units = [(r["uid"].rsplit("-", 1)[0], {"E1": dict(uid=r["uid"], role=r["split"], q=r["qQ"], ans_old=r["ans_old"],
                                                         ans_new=r["ans_new"], eps_free=r["eps"], delta=vecs[r["uid"]]), "E2": None})
                 for r in rows]
        return M, t, torch.linalg.qr(W.double().T.cpu())[0], dev, units
    W, t = R.arm_subspace(arm)
    Q16 = torch.linalg.qr(W.double().T.cpu())[0]
    if arm == "C21":
        M = R.R23.model("gpt2_coconut")
        _, vecs = c1_units()
        e1 = {u["uid"]: u for u in R.arm_units("C21")}
        data = {s: C.gsm(s) for s in ["test", "valid"]}
        by_q = {}
        for r in R34.jl(C.RESULTS / "attack_energy_in_das/units.jsonl"):
            if r["target"]["full"]:
                by_q.setdefault(r["uid"].rsplit("-", 1)[0], {})[r["kind"]] = r
        qs = sorted(q for q, v in by_q.items() if set(v) == {"E1", "E2"})
        rng = np.random.default_rng(zlib.crc32(b"c34-pilot"))  # the pilot's order; the pilot took the first 40
        qs = [qs[i] for i in rng.permutation(len(qs))][R34.N_Q:]
        units = []
        for q in qs:
            s, idx = q.split("-")[0], int(q.split("-")[1])
            e2 = by_q[q]["E2"]
            units.append((q, {"E1": e1[by_q[q]["E1"]["uid"]],
                              "E2": dict(uid=e2["uid"], q=data[s][idx]["question"], ans_new=e2["ans_new"],
                                         delta=vecs[f"{e2['uid']}|th2|delta"].reshape(-1))}))
        return M, t, Q16, "cpu", units
    M = R.R23.model("codi_gpt2")
    e1 = {u["uid"]: u for u in R.arm_units("A2")}
    c23 = C.RESULTS / "codi_das_and_attacks"
    ub = {u["uid"]: u for s in ["test", "valid"] for u in json.load(open(c23 / "units" / f"codi_gpt2_gsm8k_{s}.json"))}
    e2rows = {r["uid"]: r for f in sorted(glob.glob(str(c23 / "attacks" / "A2_*_s*of*.jsonl"))) for r in R34.jl(f)
              if r["kind"] == "E2" and r["eps"] is not None and r.get("s2_ok")}
    qs = sorted(q for q in {u.rsplit("-", 1)[0] for u in e1} if f"{q}-E2" in e2rows)
    rng = np.random.default_rng(zlib.crc32(b"c34x-A2"))
    qs = [qs[i] for i in rng.permutation(len(qs))][: N_UNITS[arm]]
    units = [(q, {"E1": e1[f"{q}-E1"], "E2": dict(uid=f"{q}-E2", q=ub[f"{q}-E2"]["qQ"], ans_new=ub[f"{q}-E2"]["ans_new"],
                                                    eps_c23=e2rows[f"{q}-E2"]["eps"], regen=True)}) for q in qs]
    return M, t, Q16, "cpu", units


def route(it, B, cont, zt, t, dev):
    Bf = B.float().to(dev)
    ref = {("th", t): torch.zeros(Bf.shape[1], device=dev)}
    ref[("th", t)][0] = zt.norm()
    res = pgd_min_norm(R32.Sub(it, Bf), [("th", t)], cont, steps=20, ref=ref)
    d = B @ res["delta"][("th", t)].double().cpu() if res["eps"] is not None else None
    return res, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["C21", "A2", "L1"], required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    M, t, Q16, dev, units = arm_setup(a.arm)
    H = Q16.shape[0]
    Bp = complement(Q16)
    fams = {f["uid"]: f for s in ["test", "valid"] for f in R32.QV.families(s)}
    rows = []
    for n, (q, us) in enumerate(units[: a.limit][a.shard::a.nshards]):
        u1 = us["E1"]
        it = R.Item(M, u1["q"])
        zt = it.z0[t - 1].float()
        F = ReadoutD(it, t, M.answer_ids(u1["ans_old"]), dev)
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
        nc = len(mu)
        tol = 1e-9 * float(mu[0])
        feasible = all(float(mu[nc - 16 + i]) - tol <= float(lam[i]) <= float(mu[i]) + tol for i in range(16))
        lam_fd = R34.fd_spectrum(F, Q16)
        model_err = float(torch.median((lam_fd / lam).log().abs()))
        rec = dict(qid=q, arm=a.arm, feasible=feasible, tau2=tau2, model_err=model_err, model_ok=model_err <= R34.ACC_MODEL, gm=[])
        bases = []
        for k in range(R34.K_GM):
            g = torch.Generator().manual_seed(zlib.crc32(f"c34-gm-{q}-{k}".encode()))
            Bc = R34.gm_draw(mu, U, lam, g) if feasible else None
            if Bc is None:
                rec["gm"].append(dict(k=k, built=False))
                bases.append(None)
                continue
            B = Bp @ Bc
            lam_gm = R34.fd_spectrum(F, B)
            err_max = float((lam_gm / lam_fd).log().abs().max())
            err_tr = float(abs(np.log(float(lam_gm.sum()) / float(lam_fd.sum()))))
            rec["gm"].append(dict(k=k, built=True, err_max=err_max, err_trace=err_tr, accepted=err_max <= R34.ACC_MAX and err_tr <= R34.ACC_TRACE,
                                  orth_err=float((B.T @ B - torch.eye(16, dtype=F64)).abs().max()), code_err=float((Q16.T @ B).abs().max())))
            bases.append(B)
        with torch.no_grad():
            rec["zero_ok"] = it.generate({})[0] == u1["ans_old"]
        rec["units"] = {}
        for kind, u in us.items():
            if u is None:
                continue
            if u.get("regen"):  # CODI E2: C23's exact deterministic call
                it2 = R.Item(M, u["q"])
                res = pgd_min_norm(it2, [("th", t)], M.answer_ids(u["ans_new"]))
                if res["eps"] is None:
                    rec["units"][kind] = dict(uid=u["uid"], reproduced=False)
                    continue
                d = res["delta"][("th", t)].detach().view(-1).double().cpu()
                with torch.no_grad():
                    ok = it2.generate({("th", t): d.float()})[0] == u["ans_new"]
                if not (ok and res["eps"] == u["eps_c23"]):
                    rec["units"][kind] = dict(uid=u["uid"], reproduced=False)
                    continue
            else:
                d = torch.as_tensor(u["delta"], dtype=F64).view(-1)
            rec["units"][kind] = dict(uid=u["uid"], reproduced=True, f_das=R34.share(Q16, d),
                                      f_gm=[R34.share(B, d) if B is not None else None for B in bases])
        acc = [k for k, g in enumerate(rec["gm"]) if g.get("accepted")]
        if feasible and rec["model_ok"] and len(acc) >= 2:
            conts = R32.continuations(M, fams[q], len(it.p)) if q in fams else []
            rec["n_cont"] = len(conts)
            cont = M.answer_ids(u1["ans_new"])
            todo = {"gm16": bases[acc[0]]} if a.arm != "L1" else {"gm16": bases[acc[0]], "das": Q16}
            rec["routes"] = {}
            for name, B in todo.items():
                res, d = route(it, B, cont, zt, t, dev)
                out = dict(eps=res["eps"], pgd_steps=res["steps"])
                if d is not None:
                    with torch.no_grad():
                        ok = it.generate({("th", t): d.float()})[0] == u1["ans_new"]
                    if ok:
                        out.update(rel_norm=float(d.norm() / zt.norm()), transfer=R32.transfer(conts, t, d))
                    else:
                        out["eps"] = None
                rec["routes"][name] = out
            if a.arm == "L1":
                rec["eps_free"] = u1["eps_free"]
        rows.append(rec)
        C.log(OUT, f"{a.arm} s{a.shard}: {n + 1}")
    with open(OUT / f"{a.arm}_s{a.shard}of{a.nshards}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
