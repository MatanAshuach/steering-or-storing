"""Attack-derived subspace from attacks toward later-step targets against one from an equal number of first-step attacks
(GPT-2 Coconut, thought 2).

  python run_later_step_attack_subspace.py build
  python run_later_step_attack_subspace.py iia        [--shard i --nshards n] [--limit N]
  python run_later_step_attack_subspace.py transplant [--shard i --nshards n] [--limit N]
Env: C59_OUT (default results/later_step_attack_subspace). CPU only. C48/C49 code and data are imported unchanged.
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
sys.path.insert(0, str(HERE.parent / "cross_problem_transplant"))
import run_cross_problem_transplant as R49  # noqa: E402  (through it C48, C47, C44B, C40)

R48, R47, R44B, C = R49.R48, R49.R47, R49.R44B, R49.C
R = R49.R
OUT = Path(os.environ.get("C59_OUT", C.RESULTS / "later_step_attack_subspace"))
KEY, T = "gpt2", 2
C1_RES = C.CYBER / "gpt2_coconut_attacks" / "results"
IIA_ARMS = ["das", "atk", "atkE1n", "atkE2", "pca_d"] + [f"rand{j}" for j in range(R48.N_RAND)]
TP_ARMS = ["atk", "atkE1n", "atkE2"]


def e2_deltas():
    rows = [r for r in map(json.loads, open(C.RESULTS / "attack_energy_in_das" / "units.jsonl")) if r["kind"] == "E2" and r["target"]["full"]]
    vecs = {}
    for f in sorted(glob.glob(str(C1_RES / "gpt2_coconut_*_vecs.npz"))):
        with np.load(f) as z:
            vecs.update({k: z[k] for k in z.files if k.endswith("|th2|delta")})
    out = [(r["uid"], vecs[f"{r['uid']}|th2|delta"].reshape(-1)) for r in rows if f"{r['uid']}|th2|delta" in vecs]
    return out, len(rows)


def cmd_build(a):
    (OUT / KEY).mkdir(parents=True, exist_ok=True)
    old = torch.load(C.RESULTS / "attack_derived_subspace" / KEY / "bases.pt")
    e2, n_rows = e2_deltas()
    norms = [float(np.linalg.norm(d)) for _, d in e2]
    g3 = len(e2) >= 120 and all(np.isfinite(d).all() for _, d in e2) and min(norms) > 0
    U = R47.units(KEY)
    sel = sorted(np.random.default_rng(59).choice(len(U), len(e2), replace=False))
    bases = {k: old[k] for k in ["das", "atk", "pca_d"] + [f"rand{j}" for j in range(R48.N_RAND)]}
    bases["atkE2"], fe2 = R48.top_energy_basis([d for _, d in e2])
    bases["atkE1n"], fe1 = R48.top_energy_basis([U[i]["delta"] for i in sel])
    ov = lambda x, y: R48.overlap(bases[x], bases[y])
    info = {"n_E2_rows": n_rows, "n_E2_vectors": len(e2), "n_E1_subsample": len(sel), "G3": bool(g3),
            "energy_captured": {"atkE2": fe2, "atkE1n": fe1},
            "overlap": {f"{x}~{y}": ov(x, y) for x, y in [("atkE2", "das"), ("atkE1n", "das"), ("atkE2", "atkE1n"),
                                                          ("atkE2", "atk"), ("atkE1n", "atk"), ("atkE2", "pca_d")]},
            "e2_uids": [u for u, _ in e2], "e1_uids": [U[i]["uid"] for i in sel]}
    torch.save(bases, OUT / KEY / "bases.pt")
    C.atomic_json(OUT / KEY / "geometry.json", info)
    print(json.dumps({k: v for k, v in info.items() if not k.endswith("uids")}, indent=1))


def cmd_iia(a):
    bases = torch.load(OUT / KEY / "bases.pt")
    W = {k: bases[k].T.float().contiguous() for k in IIA_ARMS}
    M = R47.model(KEY)
    ps = R48.dev_pairs(KEY)[a.shard::a.nshards][: a.limit]
    with open(OUT / KEY / f"iia_s{a.shard}of{a.nshards}.jsonl", "w") as f, torch.no_grad():
        for n, ex in enumerate(R44B.prepared(M, ps)):
            target = torch.tensor(ex["cont"])
            ok = {k: bool((R44B.interchange_logits(ex, T, w).argmax(-1).cpu() == target).all()) for k, w in W.items()}
            f.write(json.dumps(dict(idx=int(ex["idx"]), ok=ok)) + "\n")
            f.flush()
            C.log(OUT, f"iia s{a.shard}: {n + 1}/{len(ps)}")


def cmd_transplant(a):
    bases = torch.load(OUT / KEY / "bases.pt")
    W = {k: bases[k].T.float().contiguous() for k in TP_ARMS}
    M = R47.model(KEY)
    rows = json.load(open(C.RESULTS / "cross_problem_transplant" / "donors.json"))[KEY]["receivers"][a.shard::a.nshards][: a.limit]
    with open(OUT / KEY / f"tp_s{a.shard}of{a.nshards}.jsonl", "w") as f, torch.no_grad():
        for n, r in enumerate(rows):
            it = R.Item(M, r["qQ"])
            zQ = it.z0[T - 1]
            rec = dict(idx=r["idx"], clean=it.generate({})[0], donors={})
            for typ, ds in [("own", [dict(idx=r["idx"], side="E", q=r["qE"], ans=r["ans_new"])]), ("alt", r["alt"])]:
                rec["donors"][typ] = []
                for d in ds:
                    diff = R.Item(M, d["q"]).z0[T - 1] - zQ
                    preds = {k: it.generate({("th", T): (diff @ w.T) @ w})[0] for k, w in W.items()}
                    rec["donors"][typ].append(dict(idx=d["idx"], side=d["side"], ans=d["ans"], pred=preds))
            f.write(json.dumps(rec) + "\n")
            f.flush()
            C.log(OUT, f"tp s{a.shard}: {n + 1}/{len(rows)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "iia", "transplant"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"build": cmd_build, "iia": cmd_iia, "transplant": cmd_transplant}[a.cmd](a)


if __name__ == "__main__":
    main()
