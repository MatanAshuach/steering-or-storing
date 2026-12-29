"""Attack-derived subspace (the 16 directions with the largest share of the stored attacks' energy) and its interchange
accuracy on the DAS development pairs.

  python run_attack_derived_subspace.py build --model gpt2|codi|llama [--limit N]
  python run_attack_derived_subspace.py iia   --model gpt2|codi|llama [--shard i --nshards n] [--limit N]
Env: C48_DEVICE (default cpu), C48_OUT. Outputs: results/attack_derived_subspace/<model>/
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
sys.path.insert(0, str(HERE.parent / "variance_subspaces"))
import run_variance_subspaces as R47  # noqa: E402  (models, code bases, stored attacks, PCA geometry; through it C44B, C40, C27, C23)

R44B, R40, R27, R23, C = R47.R44B, R47.R40, R47.R27, R47.R23, R47.C
OUT = Path(os.environ.get("C48_OUT", C.RESULTS / "attack_derived_subspace"))
F64, RANK, N_RAND = torch.float64, 16, 5
MODELS = R47.MODELS


def dev_pairs(key):
    if key == "gpt2":
        return R40.split_pairs(R40.train_pairs())[1]
    return (R23.load_pairs() if key == "codi" else R27.load_pairs())[1]


def top_energy_basis(deltas):
    """Top-16 eigenvectors of sum of normalised outer products: the 16-dim subspace with the largest mean energy share."""
    D = torch.stack([torch.as_tensor(d, dtype=F64) / np.linalg.norm(d) for d in deltas])
    ev, V = torch.linalg.eigh(D.T @ D)
    return V.flip(1)[:, :RANK].contiguous(), float(ev.flip(0)[:RANK].sum() / ev.sum())


def overlap(A, B):
    return float((A.T @ B).pow(2).sum()) / RANK


def cmd_build(a):
    key = a.model
    out = OUT / key
    out.mkdir(parents=True, exist_ok=True)
    Q0 = R47.code_basis(key)  # before any model is loaded (Exp 22's loader reads module-level sizes)
    U = R47.units(key)
    U = U[:: max(1, len(U) // a.limit)] if a.limit else U  # a dry-run limit samples across both splits
    bases, info = {"das": Q0}, {"model": key, "n_attacks": len(U)}
    for name, sel in [("atk", lambda u: True), ("atk_test", lambda u: u["split"] == "test"),
                      ("atk_valid", lambda u: u["split"] != "test")]:
        ds = [u["delta"] for u in U if sel(u)]
        bases[name], frac = top_energy_basis(ds)
        info[name] = {"n": len(ds), "energy_captured": frac, "overlap_with_das": overlap(Q0, bases[name])}
    info["atk_test_vs_valid_overlap"] = overlap(bases["atk_test"], bases["atk_valid"])
    # C47's natural-variation subspaces (computed by C47 for GPT-2 and CODI; for Llama, C47's own code into C48's folder)
    c47 = C.RESULTS / "variance_subspaces" / key / "pca_bases.pt"
    if not c47.exists():
        R47.OUT = OUT / "pca"
        R47.cmd_geometry(argparse.Namespace(model=key, limit=a.limit))
        c47 = OUT / "pca" / key / "pca_bases.pt"
    info["pca_source"] = str(c47.relative_to(C.RESULTS)) if c47.is_relative_to(C.RESULTS) else str(c47)
    for name, B in torch.load(c47).items():
        bases[name] = B.double()
        info[name] = {"overlap_with_das": overlap(Q0, bases[name]), "overlap_with_atk": overlap(bases["atk"], bases[name])}
    H = Q0.shape[0]
    for j in range(N_RAND):
        g = torch.Generator().manual_seed(zlib.crc32(f"c48-rand-{key}-{j}".encode()))
        bases[f"rand{j}"] = torch.linalg.qr(torch.randn(H, RANK, generator=g, dtype=F64))[0]
    torch.save(bases, out / "bases.pt")
    C.atomic_json(out / "geometry.json", info)
    print(json.dumps(info, indent=1))


def cmd_iia(a):
    key = a.model
    _, t, _ = MODELS[key]
    out = OUT / key
    bases = torch.load(out / "bases.pt")
    M = R47.model(key)
    ps = dev_pairs(key)[a.shard::a.nshards][: a.limit]
    W = {k: B.T.float().contiguous() for k, B in bases.items()}  # rows span the subspace, as DAS's W
    rows = []
    with torch.no_grad():
        for n, ex in enumerate(R44B.prepared(M, ps)):
            target = torch.tensor(ex["cont"])
            ok = {k: bool((R44B.interchange_logits(ex, t, w).argmax(-1).cpu() == target).all()) for k, w in W.items()}
            rows.append(dict(idx=int(ex["idx"]), ok=ok))
            C.log(OUT, f"{key} iia s{a.shard}: {n + 1}/{len(ps)}")
    with open(out / f"iia_s{a.shard}of{a.nshards}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "iia"])
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (cmd_build if a.cmd == "build" else cmd_iia)(a)


if __name__ == "__main__":
    main()
