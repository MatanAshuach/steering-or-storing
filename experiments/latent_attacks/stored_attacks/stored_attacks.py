"""The stored first-step attack vectors of GPT-2 Coconut (C21) and CODI-GPT-2 (A2), with their questions, targets and DAS
subspaces: arm_units() and arm_subspace(), imported by the later experiments.

  python stored_attacks.py export                                  # GPT-2 Coconut: collect the vectors of gpt2_coconut_attacks
  python stored_attacks.py rerun --split S --shard i --nshards n   # CODI-GPT-2: repeat the attacks and keep their vectors
Outputs: results/stored_attacks/deltas/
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
sys.path[:0] = [str(CYBER / "codi_das_and_attacks"), str(CYBER / "attack_energy_in_das"), str(CYBER / "gpt2_das_basis")]
import run_codi_das_and_attacks as R23  # noqa: E402  (model(), subspace(), rand_proj())
import latent_forward as C  # noqa: E402  (on sys.path via run_codi_das_and_attacks)
from attack_engine.engine import Item, pgd_min_norm  # noqa: E402
from run_attack_energy_in_das import c1_units  # noqa: E402

OUT = Path(os.environ.get("STORED_ATTACKS_OUT", C.RESULTS / "stored_attacks"))
C21_OUT = C.RESULTS / "attack_energy_in_das"
C23_OUT = C.RESULTS / "codi_das_and_attacks"
H = 768
F64 = torch.float64


def jl(path):
    return [json.loads(l) for l in open(path)]


def codi_rows(split=None):
    """CODI-GPT-2's successful first-step attacks (records of codi_das_and_attacks)."""
    rows = [r for f in sorted(glob.glob(str(C23_OUT / "attacks" / "A2_*_s*of*.jsonl"))) for r in jl(f)]
    return [r for r in rows if r["eps"] is not None and r.get("s2_ok") and r["kind"] == "E1" and (split is None or r["split"] == split)]


# ---------------------------------------------------------------- delta vectors

def cmd_export(a):
    rows, vecs = c1_units()
    U = [u for u in jl(C21_OUT / "units.jsonl") if u["kind"] == "E1" and u["target"]["full"]]
    (OUT / "deltas").mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "deltas" / "C21.npz", **{u["uid"]: vecs[f"{u['uid']}|th2|delta"].reshape(-1) for u in U})
    print(f"C21: {len(U)} first-step attack vectors exported")


def cmd_rerun(a):
    M = R23.model("codi_gpt2")
    W, t = R23.subspace()
    P = W.T @ W
    units = {u["uid"]: u for u in json.load(open(C23_OUT / "units" / f"codi_gpt2_gsm8k_{a.split}.json"))}
    rows = codi_rows(a.split)[a.shard::a.nshards][: a.limit]
    vecs, recs = {}, []
    for n, r in enumerate(rows):
        u = units[r["uid"]]
        it = Item(M, u["qQ"])
        res = pgd_min_norm(it, [("th", t)], M.answer_ids(u["ans_new"]))  # the call of codi_das_and_attacks
        rec = dict(uid=r["uid"], eps_c23=r["eps"], eps=res["eps"], f_P_c23=r["f_P"])
        if res["eps"] is not None:
            d = res["delta"][("th", t)].detach().view(-1)
            with torch.no_grad():
                rec["target_ok"] = it.generate({("th", t): d})[0] == u["ans_new"]
            rec["f_P"] = float((P @ d) @ (P @ d) / (d @ d))
            vecs[r["uid"]] = d.numpy()
        rec["reproduced"] = rec["eps"] == rec["eps_c23"] and bool(rec.get("target_ok"))
        recs.append(rec)
        if n % 10 == 0:
            C.log(OUT, f"rerun {a.split} s{a.shard}: {n + 1}/{len(rows)}")
    (OUT / "deltas").mkdir(parents=True, exist_ok=True)
    tag = f"A2_{a.split}_s{a.shard}of{a.nshards}"
    np.savez(OUT / "deltas" / f"{tag}.npz", **vecs)
    with open(OUT / "deltas" / f"regen_{tag}.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


def arm_units(arm):
    """Attack vector, question, answers, stored predictions and random-subspace seed of every attacked question."""
    out = []
    if arm == "C21":
        data = {s: C.gsm(s) for s in ["test", "valid"]}
        with np.load(OUT / "deltas" / "C21.npz") as z:
            for u in jl(C21_OUT / "units.jsonl"):
                if u["kind"] != "E1" or not u["target"]["full"]:
                    continue
                idx = int(u["uid"].split("-")[1])
                out.append(dict(uid=u["uid"], role=u["split"], q=data[u["split"]][idx]["question"], ans_old=u["ans_old"],
                                ans_new=u["ans_new"], stored=u["preds"], f_P_stored=u["f_P"],
                                seed=21_000 + 1009 * (u["split"] == "valid") + idx, delta=z[u["uid"]]))
        return out
    units = {u["uid"]: u for s in ["test", "valid"] for u in json.load(open(C23_OUT / "units" / f"codi_gpt2_gsm8k_{s}.json"))}
    regen = {r["uid"]: r for f in glob.glob(str(OUT / "deltas" / "regen_A2_*.jsonl")) for r in jl(f)}
    vecs = {}
    for f in sorted(glob.glob(str(OUT / "deltas" / "A2_*_s*of*.npz"))):
        with np.load(f) as z:
            vecs.update({k: z[k] for k in z.files})
    for r in codi_rows():
        if not regen.get(r["uid"], {}).get("reproduced"):
            continue  # only attacks whose rerun reaches the stored budget and the target
        u = units[r["uid"]]
        out.append(dict(uid=r["uid"], role=r["split"], q=u["qQ"], ans_old=u["ans_old"], ans_new=u["ans_new"],
                        stored=r["preds"], f_P_stored=r["f_P"], seed=23_000 + zlib.crc32(r["uid"].encode()) % 1_000_000,
                        delta=vecs[r["uid"]]))
    return out


def arm_subspace(arm):
    if arm == "C21":
        from das_basis import das_matrix  # noqa  (gpt2_coconut_das, das_t2_r16)
        return das_matrix("cpu")[0], 2
    return R23.subspace()


# ---------------------------------------------------------------- control constructions (float64)

def complement(P, extra=None):
    """Orthonormal basis [H, m] of the complement of P (and of the columns of extra)."""
    Cp = torch.eye(H, dtype=F64) - P
    if extra is not None:
        Cp = Cp - extra @ extra.T
    ev, V = torch.linalg.eigh((Cp + Cp.T) / 2)
    return V[:, ev > 0.5]


def haar(m, seed):
    g = torch.Generator().manual_seed(seed)
    Q, Rr = torch.linalg.qr(torch.randn(m, m, generator=g, dtype=F64))
    return Q * torch.sign(torch.diagonal(Rr))


def pca_basis(P, residuals, seed):
    """Energy-ordered (uncentred PCA) directions of the other split's residuals, completed with random complement directions."""
    _, S, Vt = torch.linalg.svd(residuals, full_matrices=False)
    V = Vt[S > 1e-8 * S[0]].T
    V = torch.linalg.qr(V - P @ V)[0]  # exactly inside the complement of P, order kept
    rest = complement(P, V)
    return torch.cat([V, rest @ haar(rest.shape[1], seed)], 1), V.shape[1]


def remove_energy(d, B, E):
    """Remove exactly energy E from d along the ordered orthonormal columns of B (last direction partially).
    Returns (d', number of directions touched, removed energy per direction) or None if B·d holds less than E."""
    c = B.T @ d
    cum = torch.cumsum(c ** 2, 0)
    if cum[-1] < E:
        return None
    k = int(torch.searchsorted(cum, torch.tensor([E], dtype=F64))[0])
    rem = E - (cum[k - 1] if k > 0 else 0.0)
    new = c[: k + 1].clone()
    new[:k] = 0.0
    new[k] = torch.sign(c[k]) * torch.sqrt(torch.clamp(c[k] ** 2 - rem, min=0.0))
    removed = c[: k + 1] ** 2 - new ** 2
    return d - B[:, : k + 1] @ (c[: k + 1] - new), k + 1, removed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "rerun"])
    ap.add_argument("--split")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"export": cmd_export, "rerun": cmd_rerun}[a.cmd](a)


if __name__ == "__main__":
    main()
