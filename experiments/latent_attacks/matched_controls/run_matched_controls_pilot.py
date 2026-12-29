"""Sensitivity-matched control subspaces for the DAS subspace (pilot).

  python run_matched_controls_pilot.py gm    [--shard i --nshards n] [--limit N]           # Part A analytic (GPT-2 Coconut, 40 questions)
  python run_matched_controls_pilot.py route [--shard i --nshards n] [--limit N]           # Part A causal gm16 route (needs gm outputs)
  python run_matched_controls_pilot.py paths --arm C21|A2 [--shard i --nshards n] [--limit N]   # Part B
Outputs: results/matched_controls_pilot/{gm,route,paths}_*.jsonl and gm_bases_*.npz
"""
import argparse
import glob
import json
import os
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CYBER = HERE.parent
sys.path[:0] = [str(CYBER / "stored_attacks"), str(CYBER / "readout_jacobian"), str(CYBER / "restricted_routes")]
import stored_attacks as R  # noqa: E402  (attacked questions, stored vectors, subspaces, complement())
import readout_tools as R31  # noqa: E402  (Readout finite-difference map; unchanged)
import run_restricted_routes as R32  # noqa: E402  (Sub, continuations, transfer, QV)
from run_attack_energy_in_das import c1_units  # noqa: E402
from attack_engine.engine import LR, pgd_min_norm  # noqa: E402

C = R.C
OUT = Path(os.environ.get("C34_OUT", C.RESULTS / "matched_controls_pilot"))
C31_OUT = Path(os.environ.get("C31_OUT", C.RESULTS / "readout_jacobian"))
E14 = C.PROJECT / "input_edits/data"
F64 = torch.float64
N_Q, TOPK, PROBES, POWER, N_TAIL, K_GM, T = 40, 64, 80, 2, 8, 4, 2
ALPHAS, MODES = [0.25, 0.5, 1.0, 1.5], ["full", "direct", "prop"]
ACC_MODEL, ACC_MAX, ACC_TRACE = 0.10, 0.25, 0.10  # acceptance rules, fixed before any concentration


def jl(path):
    return [json.loads(l) for l in open(path)]


def pilot_questions():
    """40 seeded questions with both a causal E1 and a causal E2 C21 unit -> {qid: {"E1": row, "E2": row}}."""
    by_q = defaultdict(dict)
    for r in jl(C.RESULTS / "attack_energy_in_das/units.jsonl"):
        if r["target"]["full"]:
            by_q[r["uid"].rsplit("-", 1)[0]][r["kind"]] = r
    qs = sorted(q for q, v in by_q.items() if set(v) == {"E1", "E2"})
    rng = np.random.default_rng(zlib.crc32(b"c34-pilot"))
    qs = [qs[i] for i in rng.permutation(len(qs))][:N_Q]
    return {q: by_q[q] for q in qs}


def code_basis():
    W, t = R.arm_subspace("C21")
    Q16 = torch.linalg.qr(W.double().T.cpu())[0]
    return Q16, Q16 @ Q16.T


def topk(F, gen, k):
    """Randomized subspace iteration for the top-k right singular vectors of J (as C31, larger k)."""
    H = F.it.z0.shape[1]
    Om = torch.randn(H, PROBES, generator=gen, dtype=F64)
    Q = torch.linalg.qr(torch.stack([F.jv(Om[:, i])[0] for i in range(PROBES)], 1))[0]
    for _ in range(POWER):
        Z = torch.linalg.qr(torch.stack([F.jtw(Q[:, i]) for i in range(PROBES)], 1))[0]
        Q = torch.linalg.qr(torch.stack([F.jv(Z[:, i])[0] for i in range(PROBES)], 1))[0]
    Bt = torch.stack([F.jtw(Q[:, i]) for i in range(PROBES)], 1)
    _, S, Vh = torch.linalg.svd(Bt.T, full_matrices=False)
    return Vh[:k].T, S[:k]


def fd_spectrum(F, B):
    """Descending eigenvalues of (J B)^T (J B), J by finite differences."""
    JB = torch.stack([F.jv(B[:, i])[0] for i in range(B.shape[1])], 1)
    return torch.linalg.eigvalsh(JB.T @ JB).flip(0)


def gm_draw(mu, U, lam, gen):
    """One gain-matched basis in complement coordinates: mix an unused high and an unused low eigenvector per lambda_i."""
    used, cols = set(), []
    for li in lam.tolist():
        hi = [j for j in range(len(mu)) if j not in used and mu[j] >= li]
        lo = [j for j in range(len(mu)) if j not in used and mu[j] <= li]
        if not hi or not lo:
            return None
        h = hi[int(torch.randint(len(hi), (1,), generator=gen))]
        lo = [j for j in lo if j != h]
        l_ = lo[int(torch.randint(len(lo), (1,), generator=gen))]
        used |= {h, l_}
        c2 = 1.0 if mu[h] == mu[l_] else float(np.clip((li - mu[l_]) / (mu[h] - mu[l_]), 0.0, 1.0))
        cols.append(np.sqrt(c2) * U[:, h] + np.sqrt(1 - c2) * U[:, l_])
    return torch.stack(cols, 1)


def share(B, d):
    c = B.T @ d
    return float(c @ c / (d @ d))


def cmd_gm(a):
    Q16, P = code_basis()
    Bp = R.complement(P)
    M = R.R23.model("gpt2_coconut")
    rows_c1, vecs = c1_units()
    data = {s: C.gsm(s) for s in ["test", "valid"]}
    V16 = R32.c31_bases("C21")
    qs = list(pilot_questions().items())[: a.limit][a.shard::a.nshards]
    out, bases = [], {}
    for n, (q, units) in enumerate(qs):
        split, idx = q.split("-")[0], int(q.split("-")[1])
        it = R.Item(M, data[split][idx]["question"])
        F = R31.Readout(it, T, M.answer_ids(units["E1"]["ans_old"]))
        gen = torch.Generator().manual_seed(zlib.crc32(f"c34-gm-{q}".encode()))
        V, S = topk(F, gen, TOPK)
        tails = []
        for _ in range(N_TAIL):
            r = torch.randn(768, generator=gen, dtype=F64)
            r = r - V @ (V.T @ r)
            tails.append(float(F.jv(r / r.norm())[0].pow(2).sum()))
        tau2 = float(np.mean(tails))
        G = V @ torch.diag(S ** 2) @ V.T + tau2 * (torch.eye(768, dtype=F64) - V @ V.T)
        lam = torch.linalg.eigvalsh(Q16.T @ G @ Q16).flip(0)
        mu, U = torch.linalg.eigh(Bp.T @ G @ Bp)
        mu, U = mu.flip(0), U.flip(1)
        n_c = len(mu)
        tol = 1e-9 * float(mu[0])
        feasible = all(float(mu[n_c - 16 + i]) - tol <= float(lam[i]) <= float(mu[i]) + tol for i in range(16))
        lam_fd = fd_spectrum(F, Q16)
        model_err = float(torch.median((lam_fd / lam).log().abs()))
        rec = dict(qid=q, split=split, feasible=feasible, tau2=tau2, sigma=S.tolist(), lam_model=lam.tolist(),
                   lam_fd_das=lam_fd.tolist(), model_err=model_err, model_ok=model_err <= ACC_MODEL, gm=[])
        for k in range(K_GM):
            g = torch.Generator().manual_seed(zlib.crc32(f"c34-gm-{q}-{k}".encode()))
            Bc = gm_draw(mu, U, lam, g) if feasible else None
            if Bc is None:
                rec["gm"].append(dict(k=k, built=False))
                continue
            B = Bp @ Bc
            lam_gm = fd_spectrum(F, B)
            err_max = float((lam_gm / lam_fd).log().abs().max())
            err_tr = float(abs(np.log(float(lam_gm.sum()) / float(lam_fd.sum()))))
            rec["gm"].append(dict(k=k, built=True, orth_err=float((B.T @ B - torch.eye(16, dtype=F64)).abs().max()),
                                  code_err=float((Q16.T @ B).abs().max()), lam_fd=lam_gm.tolist(), err_max=err_max,
                                  err_trace=err_tr, accepted=err_max <= ACC_MAX and err_tr <= ACC_TRACE))
            bases[f"{q}|{k}"] = B.float().numpy()
        g = torch.Generator().manual_seed(21_000 + 1009 * (split == "valid") + idx)  # rand_proj construction of C21
        Qr = torch.linalg.qr(torch.randn(768, 16, generator=g).double())[0]
        Bv = torch.linalg.qr(torch.as_tensor(V16[units["E1"]["uid"]]).double())[0] if units["E1"]["uid"] in V16 else None
        rec["units"] = {}
        for kind in ["E1", "E2"]:
            u = units[kind]
            d = torch.as_tensor(vecs[f"{u['uid']}|th2|delta"].reshape(-1), dtype=F64)
            with torch.no_grad():
                ok = it.generate({("th", T): d.float()})[0] == u["ans_new"]
            rec["units"][kind] = dict(uid=u["uid"], target_ok=ok, f_das=share(Q16, d), f_rand16=share(Qr, d),
                                      f_v16=share(Bv, d) if Bv is not None else None,
                                      f_gm=[share(torch.as_tensor(bases[f"{q}|{k}"]).double(), d) if f"{q}|{k}" in bases else None
                                            for k in range(K_GM)])
        with torch.no_grad():
            rec["zero_ok"] = it.generate({})[0] == units["E1"]["ans_old"]
        uu = torch.randn(768, generator=gen, dtype=F64)
        uu = uu / uu.norm()
        Ju, _ = F.jv(uu)  # adjoint test as C31: seeded random unit u, w
        w = torch.randn(Ju.shape[0], generator=gen, dtype=F64)
        w = w / w.norm()
        rec["adjoint_err"] = float(abs(w @ Ju - F.jtw(w) @ uu) / Ju.norm())
        out.append(rec)
        C.log(OUT, f"gm s{a.shard}: {n + 1}/{len(qs)}")
    tag = f"s{a.shard}of{a.nshards}"
    np.savez(OUT / f"gm_bases_{tag}.npz", **bases)
    with open(OUT / f"gm_{tag}.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")


def cmd_route(a):
    gm = {r["qid"]: r for f in glob.glob(str(OUT / "gm_s*of*.jsonl")) for r in jl(f)}
    bases = {}
    for f in glob.glob(str(OUT / "gm_bases_s*of*.npz")):
        with np.load(f) as z:
            bases.update({k: z[k] for k in z.files})
    M = R.R23.model("gpt2_coconut")
    Q16, P = code_basis()
    fams = {f["uid"]: f for s in ["test", "valid"] for f in R32.QV.families(s)}
    units = {u["uid"]: u for u in R.arm_units("C21")}
    todo = []
    for q, units_q in pilot_questions().items():
        r = gm.get(q)
        acc = [g["k"] for g in (r or {}).get("gm", []) if g.get("accepted")]
        if r and r["feasible"] and r["model_ok"] and len(acc) >= 2:
            todo.append((q, units_q["E1"]["uid"], acc[0]))
    todo = todo[: a.limit][a.shard::a.nshards]
    rows = []
    for n, (q, uid, k) in enumerate(todo):
        u = units[uid]
        it = R.Item(M, u["q"])
        zt = it.z0[T - 1].float()
        B = torch.as_tensor(bases[f"{q}|{k}"]).float()
        ref = {("th", T): torch.zeros(16)}
        ref[("th", T)][0] = zt.norm()
        res = pgd_min_norm(R32.Sub(it, B), [("th", T)], M.answer_ids(u["ans_new"]), steps=20, ref=ref)
        rec = dict(qid=q, uid=uid, k=k, split=u["role"], eps=res["eps"], pgd_steps=res["steps"])
        fam = fams.get(q)
        conts = R32.continuations(M, fam, len(it.p)) if fam is not None else []
        rec["n_cont"] = len(conts)
        if res["eps"] is not None:
            d = B.double() @ res["delta"][("th", T)].double()
            with torch.no_grad():
                ok = it.generate({("th", T): d.float()})[0] == u["ans_new"]
            rec["confirmed"] = ok
            if ok:
                rec.update(rel_norm=float(d.norm() / zt.norm()), f_P=float((P @ d).pow(2).sum() / d.pow(2).sum()),
                           transfer=R32.transfer(conts, T, d))
            else:
                rec["eps"] = None
        rows.append(rec)
        C.log(OUT, f"route s{a.shard}: {n + 1}/{len(todo)}")
    with open(OUT / f"route_s{a.shard}of{a.nshards}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def path_emb(it, t, v, mode):
    z0 = it.z0
    if mode == "clean":
        th = z0.clone()
    elif mode == "direct":
        th = z0.clone()
        th[t - 1] = z0[t - 1] + v.to(z0)
    else:
        th = it.thoughts({("th", t): v.float()})[0].clone()
        if mode == "prop":
            th[t - 1] = z0[t - 1]
    emb = it.emb0.clone()
    emb[0, it.lat] = th.to(emb)
    return emb


def logp(it, emb, cont):
    x = torch.cat([emb, it.M.embedding(torch.tensor([cont[:-1]], dtype=torch.long)).to(emb)], 1)
    lg = it.M.base_causallm(inputs_embeds=x).logits[0, it.e: it.e + len(cont)].float()
    return float(torch.log_softmax(lg, -1).gather(1, torch.tensor(cont).view(-1, 1)).sum())


@torch.no_grad()
def cmd_paths(a):
    W, t = R.arm_subspace(a.arm)
    Q16 = torch.linalg.qr(W.double().T.cpu())[0]
    P = Q16 @ Q16.T
    M = R.R23.model("gpt2_coconut" if a.arm == "C21" else "codi_gpt2")
    edits = {s: {r["idx"]: r for r in json.load(open(E14 / f"edits_{s}.json"))} for s in ["test", "valid"]}
    U = R.arm_units(a.arm)
    if a.arm == "C21":
        keep = {v["E1"]["uid"] for v in pilot_questions().values()}
        U = [u for u in U if u["uid"] in keep]
    else:
        rng = np.random.default_rng(zlib.crc32(b"c34-pilot-A2"))
        U = [U[i] for i in rng.permutation(len(U))][:N_Q]
    U = U[: a.limit][a.shard::a.nshards]
    rows = []
    for n, u in enumerate(U):
        split, idx = u["role"], int(u["uid"].split("-")[1])
        it = R.Item(M, u["q"])
        ct, cc = M.answer_ids(u["ans_new"]), M.answer_ids(u["ans_old"])
        d = torch.as_tensor(u["delta"], dtype=F64)
        dnat = R.Item(M, edits[split][idx]["edits"]["E1"]["question"]).z0[t - 1].double() - it.z0[t - 1].double()
        src = {"delta": d, "c1": P @ dnat, "nat": dnat, "nat_perp": dnat - P @ dnat}
        e0 = path_emb(it, t, None, "clean")
        m0 = logp(it, e0, ct) - logp(it, e0, cc)
        rec = dict(uid=u["uid"], qid=u["uid"].rsplit("-", 1)[0], split=split, m_clean=m0,
                   zero_ok=M.readout_generate(it.p, e0, LR.prefix_cache(M, e0, it.e)) == u["ans_old"],
                   norms={k: float(v.norm()) for k, v in src.items()}, m={}, greedy={})
        for k, v in src.items():
            rec["m"][k] = {}
            for al in ALPHAS:
                rec["m"][k][str(al)] = {}
                for mode in MODES:
                    e = path_emb(it, t, (al * v).float(), mode)
                    rec["m"][k][str(al)][mode] = logp(it, e, ct) - logp(it, e, cc)
            rec["greedy"][k] = {}
            for mode in MODES:
                e = path_emb(it, t, v.float(), mode)
                p = M.readout_generate(it.p, e, LR.prefix_cache(M, e, it.e))
                rec["greedy"][k][mode] = {"target": p == u["ans_new"], "clean": p == u["ans_old"]}
        rows.append(rec)
        C.log(OUT, f"paths {a.arm} s{a.shard}: {n + 1}/{len(U)}")
    with open(OUT / f"paths_{a.arm}_s{a.shard}of{a.nshards}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gm", "route", "paths"])
    ap.add_argument("--arm", choices=["C21", "A2"], default="C21")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"gm": cmd_gm, "route": cmd_route, "paths": cmd_paths}[a.cmd](a)


if __name__ == "__main__":
    main()
