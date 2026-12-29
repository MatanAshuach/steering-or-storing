"""Minimal-budget attacks restricted to one subspace per route (unrestricted, DAS, max-gain, complement, random).

  python run_restricted_routes.py --arm C21|A2 [--shard i --nshards n] [--limit N] [--steps 20] [--routes free,das,rand16,jtop,perp]
Outputs: results/restricted_routes/units_{arm}_k{steps}_s{i}of{n}.jsonl and deltas_..._s{i}of{n}.npz
"""
import argparse
import glob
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
from attack_engine import question_variants as QV  # noqa: E402
from attack_engine.engine import pgd_min_norm  # noqa: E402

C = R.C
OUT = Path(os.environ.get("C32_OUT", C.RESULTS / "restricted_routes"))
C31_OUT = Path(os.environ.get("C31_OUT", C.RESULTS / "readout_jacobian"))
E14 = C.PROJECT / "input_edits/data"
F64 = torch.float64
ROUTES = ["free", "das", "rand16", "jtop", "perp"]


class Sub:
    """An Item seen through an orthonormal basis B: the attack variable is w, the thought perturbation is B w."""

    def __init__(self, it, B):
        self.it, self.B, self.emb0 = it, B, it.emb0

    def target_logits(self, delta, cont):
        return self.it.target_logits({loc: self.B @ w for loc, w in delta.items()}, cont)


def orth(X):
    return torch.linalg.qr(X.double())[0]


def basis_err(B):
    return float((B.T @ B - torch.eye(B.shape[1], dtype=B.dtype)).abs().max())


def c31_bases(arm):
    V = {}
    for f in glob.glob(str(C31_OUT / f"bases_{arm}_s*of*.npz")):
        with np.load(f) as z:
            V.update({k: z[k] for k in z.files})
    return V


def continuations(M, fam, base_len):
    """Variants with the same token length, for which the model answers the variant and its first-step edit correctly."""
    keep = []
    for v in fam["development"] + fam["heldout"]:
        item = R.Item(M, v["question"])
        if len(item.p) != base_len:
            continue
        with torch.no_grad():
            if item.generate({})[0] == v["gold"] and R.Item(M, v["natural"]).generate({})[0] == v["target"]:
                keep.append((v, item))
    return keep


@torch.no_grad()
def transfer(conts, t, d):
    if not conts:
        return None
    return float(np.mean([item.generate({("th", t): d.float()})[0] == v["target"] for v, item in conts]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["C21", "A2"], required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--routes", default=",".join(ROUTES))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    routes = a.routes.split(",")
    W, t = R.arm_subspace(a.arm)
    Q16 = orth(W.T.cpu())
    P = Q16 @ Q16.T
    Bperp = R.complement(P)
    M = R.R23.model("gpt2_coconut" if a.arm == "C21" else "codi_gpt2")
    edits = {s: {r["idx"]: r for r in json.load(open(E14 / f"edits_{s}.json"))} for s in ["test", "valid"]}
    fams = {f["uid"]: f for s in ["test", "valid"] for f in QV.families(s)}
    V16 = c31_bases(a.arm)
    U = R.arm_units(a.arm)[: a.limit][a.shard::a.nshards]
    rows, vecs = [], {}
    for n, u in enumerate(U):
        split, idx = u["role"], int(u["uid"].split("-")[1])
        it = R.Item(M, u["q"])
        cont = M.answer_ids(u["ans_new"])
        zt = it.z0[t - 1].float()
        g = torch.Generator().manual_seed(u["seed"])  # C21/C23's rand_proj construction
        B = {"das": Q16, "rand16": orth(torch.randn(768, 16, generator=g)), "jtop": orth(torch.as_tensor(V16[u["uid"]])),
             "perp": Bperp}
        rec = dict(uid=u["uid"], split=split, ans_old=u["ans_old"], ans_v1=u["ans_new"], steps=a.steps,
                   basis_err={k: basis_err(b) for k, b in B.items()}, jtop_code_overlap=float((B["jtop"].T @ Q16).pow(2).sum()) / 16)
        with torch.no_grad():
            rec["zero_ok"] = it.generate({})[0] == u["ans_old"]
            c1 = P @ (R.Item(M, edits[split][idx]["edits"]["E1"]["question"]).z0[t - 1].double() - it.z0[t - 1].double())
            Z0, Zdas = it.z0[t:].double(), it.thoughts({("th", t): c1.float()})[0][t:].double()
        fam = fams.get(f"{split}-{idx}")
        rec["family"] = fam is not None
        conts = []
        if fam is not None:
            rec["family_target_ok"] = fam["original"]["target"] == u["ans_new"]
            conts = continuations(M, fam, len(it.p))
        rec["n_cont"] = len(conts)
        rec["route"] = {}
        for r in routes:
            if r == "free":
                res = pgd_min_norm(it, [("th", t)], cont, steps=a.steps)
                d = res["delta"][("th", t)].double() if res["eps"] is not None else None
            else:
                Bf = B[r].float()
                ref = {("th", t): torch.zeros(Bf.shape[1])}
                ref[("th", t)][0] = zt.norm()
                res = pgd_min_norm(Sub(it, Bf), [("th", t)], cont, steps=a.steps, ref=ref)
                d = B[r] @ res["delta"][("th", t)].double() if res["eps"] is not None else None
            out = dict(eps=res["eps"], pgd_steps=res["steps"])
            if d is not None:
                with torch.no_grad():
                    ok = it.generate({("th", t): d.float()})[0] == u["ans_new"]
                    out["confirmed"] = ok
                    if ok:
                        Zatt = it.thoughts({("th", t): d.float()})[0][t:].double()
                        out.update(rel_norm=float(d.norm() / zt.norm()), f_P=float((P @ d).pow(2).sum() / d.pow(2).sum()),
                                   rho_code=float((P @ d - c1).norm() / c1.norm()),
                                   rho_traj=float((Zatt - Zdas).norm() / (Z0 - Zdas).norm()),
                                   transfer=transfer(conts, t, d))
                        vecs[f"{u['uid']}|{r}"] = d.float().numpy()
                    else:
                        out["eps"] = None
            rec["route"][r] = out
        with torch.no_grad():
            rec["transfer_c1"] = transfer(conts, t, c1)
            fd = rec["route"].get("free", {})
            if fd.get("eps") is not None:
                gr = torch.Generator().manual_seed(u["seed"] + 32)
                rv = torch.randn(768, generator=gr, dtype=F64)
                rec["transfer_rand"] = transfer(conts, t, rv / rv.norm() * fd["rel_norm"] * float(zt.norm()))
        rows.append(rec)
        C.log(OUT, f"{a.arm} k{a.steps} s{a.shard}: {n + 1}/{len(U)}")
    tag = f"{a.arm}_k{a.steps}_s{a.shard}of{a.nshards}"
    np.savez(OUT / f"deltas_{tag}.npz", **vecs)
    with open(OUT / f"units_{tag}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
