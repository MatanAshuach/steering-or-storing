"""Matched controls built on the gain of the number logits (logit lens at the last layer).

  python run_logit_lens_controls.py --arm C21|A2|L1 [--shard i --nshards n] [--limit N]
Outputs: results/logit_lens_controls/{arm}_s{i}of{n}.jsonl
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
from run_matched_controls import R, R34  # noqa: E402

C = R.C
F64 = torch.float64
OUT = Path(os.environ.get("C55_OUT", C.RESULTS / "logit_lens_controls"))
C34X = C.RESULTS / "matched_controls_main"
DIGITS = set("0123456789")
K_B = 16  # Stage B draws per question (fixed before the full run)


def seeded(name):
    return torch.Generator().manual_seed(zlib.crc32(name.encode()))


def number_ids(M, V):
    """Vocabulary ids whose decoded text, stripped of whitespace, is a non-empty string of digits."""
    ids = []
    for i in range(min(V, len(M.tok))):
        s = M.tok.decode([i]).strip()
        if s and set(s) <= DIGITS:
            ids.append(i)
    return torch.tensor(ids, dtype=torch.long)


class LogitReadout:
    """Logit gaps (selected tokens minus the clean token) at positions `pos` of the clean continuation, v added to
    thought t and propagated; the model's own logits, i.e. final norm + unembedding (a last-layer logit lens)."""

    def __init__(self, it, t, cont, dev, pos, ids):
        self.it, self.t, self.cont, self.dev = it, t, cont, dev
        self.h = 1e-3 * float(it.z0[t - 1].float().norm())
        self.tail = it.M.embedding(torch.tensor([cont[:-1]], dtype=torch.long, device=dev))
        self.pos = torch.tensor([it.e + p for p in pos], device=dev)
        self.clean = torch.tensor([cont[p] for p in pos], device=dev)
        self.ids = None if ids is None else ids.to(dev)

    def logits(self, v):
        emb, th = self.it.full_emb({("th", self.t): v})
        x = torch.cat([emb, self.tail.to(emb)], 1)
        return self.it.M.base_causallm(inputs_embeds=x).logits[0, self.pos].float(), th

    def __call__(self, v):
        lg, th = self.logits(v)
        ref = lg.gather(1, self.clean[:, None])
        sel = lg if self.ids is None else lg[:, self.ids]
        return (sel - ref).reshape(-1), th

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


def construction(F, Q16, Bp, seed, n_draws=R34.K_GM):
    """C34X's matched-control construction for readout F (run_matched_controls.main, same order of random draws)."""
    H = Q16.shape[0]
    gen = seeded(seed)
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
    cands = []
    for k in range(n_draws):
        Bc = R34.gm_draw(mu, U, lam, seeded(f"{seed}-{k}")) if feasible else None
        if Bc is None:
            cands.append(dict(k=k, built=False))
            continue
        B = Bp @ Bc
        lam_gm = R34.fd_spectrum(F, B)
        err_max = float((lam_gm / lam_fd).log().abs().max())
        err_tr = float(abs(np.log(float(lam_gm.sum()) / float(lam_fd.sum()))))
        cands.append(dict(k=k, built=True, B=B, lam=lam_gm.tolist(), err_max=err_max, err_trace=err_tr,
                          accepted=err_max <= R34.ACC_MAX and err_tr <= R34.ACC_TRACE,
                          orth_err=float((B.T @ B - torch.eye(16, dtype=F64)).abs().max()),
                          code_err=float((Q16.T @ B).abs().max())))
    return dict(feasible=feasible, tau2=tau2, model_err=model_err, model_ok=model_err <= R34.ACC_MODEL,
                lam_das=lam_fd.tolist(), cands=cands)


def strip(con):
    """Construction record without bases (JSON)."""
    return {k: v for k, v in con.items() if k != "cands"} | {"cands": [{a: b for a, b in c.items() if a != "B"} for c in con["cands"]]}


def margin_grad(it, t, cont_old, cont_new, dev):
    """Gradient of logit(target token) - logit(clean token) at the first position where the answers differ."""
    p = next((i for i in range(min(len(cont_old), len(cont_new))) if cont_old[i] != cont_new[i]), None)
    if p is None:
        return None
    F = LogitReadout(it, t, cont_old, dev, [p], None)
    x = torch.zeros(it.z0.shape[1], device=dev, requires_grad=True)
    lg, _ = F.logits(x)
    m = lg[0, cont_new[p]] - lg[0, cont_old[p]]
    return torch.autograd.grad(m, x)[0].double().cpu()


def stored_records(arm):
    rows = [json.loads(l) for f in sorted(glob.glob(str(C34X / f"{arm}_s*of*.jsonl"))) for l in open(f)]
    return {r["qid"]: r for r in rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["C21", "A2", "L1"], required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default=None, help="cuda: load GPT-2 Coconut / CODI-GPT-2 on the GPU (Deviation 2)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.device and a.arm != "L1":
        R.R23.model = lambda name: R.R23.C.load(name, a.device, "fp32")
    M, t, Q16, dev, units = X.arm_setup(a.arm)
    if a.device and a.arm != "L1":
        dev = a.device
    base = M.base_causallm
    Bp = X.complement(Q16)
    stored = stored_records(a.arm)
    nids = None
    rows = []
    for n, (q, us) in enumerate(units[: a.limit][a.shard::a.nshards]):
        u1 = us["E1"]
        s = stored[q]
        it = R.Item(M, u1["q"])
        zt = it.z0[t - 1].float()
        cont = M.answer_ids(u1["ans_old"])
        cont_new = M.answer_ids(u1["ans_new"])
        d = torch.as_tensor(u1["delta"], dtype=F64).view(-1)
        rec = dict(qid=q, uid=u1["uid"], split=q.split("-")[0], cont=cont, cont_new=cont_new)
        # G0: tap point and positions
        with torch.no_grad():
            emb, _ = it.full_emb({})
            tail = M.embedding(torch.tensor([cont[:-1]], dtype=torch.long, device=emb.device)).to(emb)
            out = base(inputs_embeds=torch.cat([emb, tail], 1), output_hidden_states=True)
            lg = out.logits[0, it.e: it.e + len(cont)].float()
            lm = base.get_output_embeddings()(out.hidden_states[-1][0, it.e: it.e + len(cont)]).float()
        if nids is None:
            nids = number_ids(M, lg.shape[-1])
        nset = set(nids.tolist())
        pos = [p for p in range(len(cont) - 1) if cont[p] in nset] + [len(cont) - 1]
        rec["gates"] = dict(g0_tap_rel=float((lm - lg).abs().max() / lg.abs().max()),
                            argmax_ok=lg.argmax(-1).tolist() == cont, n_pos=len(pos), n_number_ids=len(nids))
        rec["pos"] = pos
        Fh = X.ReadoutD(it, t, cont, dev)
        Fn = LogitReadout(it, t, cont, dev, pos, nids)
        Fa = LogitReadout(it, t, cont, dev, pos, None)
        # G1: adjoint test on the number-logit readout
        g = seeded(f"c55-adj-{q}")
        uu = torch.randn(Q16.shape[0], generator=g, dtype=F64)
        uu = uu / uu.norm()
        Ju = Fn.jv(uu)[0]
        ww = torch.randn(Ju.shape[0], generator=g, dtype=F64)
        ww = ww / ww.norm()
        rec["gates"]["adjoint_err"] = float(abs(ww @ Ju - Fn.jtw(ww) @ uu) / (Ju.norm() * ww.norm()))
        f_das = R34.share(Q16, d)
        rec["gates"]["f_das_err"] = abs(f_das - s["units"]["E1"]["f_das"])
        rec["f_das"] = f_das
        gm = margin_grad(it, t, cont, cont_new, dev)
        rec["g_share_das"] = R34.share(Q16, gm) if gm is not None else None
        # Stage B: controls matched in number-logit gain (all questions)
        con = construction(Fn, Q16, Bp, f"c55-gm-{q}", n_draws=K_B)
        for c in con["cands"]:
            if c.get("accepted"):
                c["f"] = R34.share(c["B"], d)
                c["lam_hidden"] = R34.fd_spectrum(Fh, c["B"]).tolist()
        rec["B"] = strip(con)
        rec["lam_num_das"] = con["lam_das"]
        rec["lam_all_das"] = R34.fd_spectrum(Fa, Q16).tolist()
        # Stage A: C34X's hidden-state-matched controls, rebuilt (questions included in C34X)
        inc = s["feasible"] and s["model_ok"] and sum(bool(x.get("accepted")) for x in s["gm"]) >= 2
        rec["c34x_included"] = inc
        if inc:
            hid = construction(Fh, Q16, Bp, f"c34-gm-{q}")
            for c, sc in zip(hid["cands"], s["gm"]):
                c["stored_accepted"] = bool(sc.get("accepted"))
                if c.get("accepted"):
                    c["f"] = R34.share(c["B"], d)
                    k = c["k"]
                    sf = s["units"]["E1"]["f_gm"][k]
                    c["f_stored"] = sf
                    c["lam_num"] = R34.fd_spectrum(Fn, c["B"]).tolist()
                    c["lam_all"] = R34.fd_spectrum(Fa, c["B"]).tolist()
                    c["g_share"] = R34.share(c["B"], gm) if gm is not None else None
            rec["A"] = strip(hid)
        rows.append(rec)
        C.log(OUT, f"{a.arm} s{a.shard}: {n + 1}/{len(units[: a.limit][a.shard::a.nshards])}")
    with open(OUT / f"{a.arm}_s{a.shard}of{a.nshards}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
