"""Decompose the stored thought-2 attacks of GPT-2 Coconut into the DAS subspace and its complement.

  python run_attack_energy_in_das.py [--out <dir>] [--device cpu] [--limit N]
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "forward_utils"), str(HERE.parent / "gpt2_das_basis")]
import latent_forward as C  # noqa: E402
from das_basis import das_matrix  # noqa: E402

C1 = HERE.parent / "gpt2_coconut_attacks/results"
E14 = C.PROJECT / "input_edits"
CONDS = ["zero", "full", "P", "notP", "Pr", "notPr"]


def c1_units():
    rows = [json.loads(l) for f in sorted(glob.glob(str(C1 / "gpt2_coconut_*_s*of*.jsonl"))) for l in open(f)]
    vecs = {}
    for f in sorted(glob.glob(str(C1 / "gpt2_coconut_*_s*of*_vecs.npz"))):
        with np.load(f) as z:
            vecs.update({k: z[k] for k in z.files if k.endswith("|th2|delta")})
    return rows, vecs


def rand_proj(H, r, seed, device):
    g = torch.Generator().manual_seed(seed)
    Q = torch.linalg.qr(torch.randn(H, r, generator=g))[0]  # [H, r], orthonormal columns
    return (Q @ Q.T).to(device), float((Q.T @ Q - torch.eye(r)).abs().max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.RESULTS / "attack_energy_in_das"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    M = C.load("gpt2_coconut", a.device, "fp32")
    W, orth = das_matrix(a.device)
    P = W.T @ W
    rows, vecs = c1_units()
    rows = rows[: a.limit]
    data = {s: C.gsm(s) for s in ["test", "valid"]}
    edits = {s: {r["idx"]: r for r in json.load(open(E14 / f"data/edits_{s}.json"))} for s in ["test", "valid"]}
    res, worst_rand_orth = [], 0.0
    C.log(out, f"C21 start: {len(rows)} units, device {a.device}")
    for n, r in enumerate(rows):
        split, idx, kind = r["split"], int(r["uid"].split("-")[1]), r["kind"]
        q = data[split][idx]["question"]
        qE = edits[split][idx]["edits"][kind]["question"]
        d = torch.as_tensor(vecs[f"{r['uid']}|th2|delta"]).view(-1).to(a.device)
        Pr, e = rand_proj(d.shape[0], 16, 21_000 + 1009 * (split == "valid") + idx + (0 if kind == "E1" else 500_000), a.device)
        worst_rand_orth = max(worst_rand_orth, e)
        it = C.Item(M, q)
        zQ2 = it.z0[1]
        zE2 = C.trajectory(M, qE)[1]
        nat = zE2 - zQ2
        comps = {"zero": torch.zeros_like(d), "full": d, "P": P @ d, "notP": d - P @ d, "Pr": Pr @ d, "notPr": d - Pr @ d}
        preds = {k: it.generate({("th", 2): v})[0] for k, v in comps.items()}
        sq = lambda v: float(v @ v)
        rec = {"uid": r["uid"], "split": split, "kind": kind, "ans_old": r["ans_old"], "ans_new": r["ans_new"],
               "c1_eps": r["res"]["th2"]["eps"], "c1_lens": r["res"]["th2"]["lens"], "c1_lens_natural": r.get("lens_natural"),
               "norm_delta": float(d.norm()), "norm_nat": float(nat.norm()),
               "f_P": sq(P @ d) / sq(d), "f_Pr": sq(Pr @ d) / sq(d), "f_nat_P": sq(P @ nat) / sq(nat),
               "f_nat_Pr": sq(Pr @ nat) / sq(nat),
               "cos_value": float((P @ d) @ (P @ nat) / ((P @ d).norm() * (P @ nat).norm()).clamp_min(1e-12)),
               "ratio_value": float((P @ d).norm() / (P @ nat).norm().clamp_min(1e-12)),
               "preds": preds, "target": {k: v == r["ans_new"] for k, v in preds.items()}}
        res.append(rec)
        if n % 40 == 0:
            C.log(out, f"{n + 1}/{len(rows)}")
    with open(out / "units.jsonl", "w") as f:
        for x in res:
            f.write(json.dumps(x) + "\n")
    rep = float(np.mean([x["target"]["full"] for x in res]))
    validity = {"das_orthonormal_err": orth, "random_orthonormal_err": worst_rand_orth,
                "zero_reproduces_clean": float(np.mean([x["preds"]["zero"] == x["ans_old"] for x in res])),
                "full_reproduces_c1_target": rep}
    validity["gates"] = {"G1_orthonormal": orth < 1e-4 and worst_rand_orth < 1e-4,
                         "G2_zero_is_clean": validity["zero_reproduces_clean"] == 1.0,
                         "G3_delta_reproduces_target": rep >= 0.95}
    validity["passed"] = all(validity["gates"].values())
    C.atomic_json(out / "validity.json", validity)
    C.log(out, f"validity {validity}")
    if not validity["passed"]:
        sys.exit("C21 validity gate failed")


if __name__ == "__main__":
    main()
