"""Per-unit minimal-budget targeted attacks at each thought.

python -m attack_engine.attack_runner --model gpt2_coconut --split test --locs th1,th2,th3,th4,th5,th6,th_all,in_op,in_ctx,in_start \\
       --out gpt2_coconut_attacks/results --lens [--limit N]
"""

import argparse
import json
import os
import sys
import time
import zlib

import numpy as np
import torch
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from attack_engine import data as D  # noqa: E402
from attack_engine.engine import EPS_GRID, K, MODELS, Item, answer_cont, freeze, load, pgd_min_norm, random_delta  # noqa: E402


def loc_list(M, u, item, name):
    if name.startswith("th") and name != "th_all":
        return [("th", int(name[2:]))]
    if name == "th_all":
        return [("th", t) for t in range(1, K + 1)]
    if name == "in_op":
        return [("in", j) for j in u["op_span"]]
    if name == "in_ctx":
        return [("in", D.ctx_position(M, u, f"ctx-{u['uid']}"))]
    if name == "in_start":
        return [("in", item.s)]
    raise ValueError(name)


def lens_fn(M):
    sys.path.insert(0, os.path.join(D.ROOT, "input_edits"))
    from run_input_edits import single_ids
    W = M.base_causallm.lm_head.weight.detach().float()

    def lens(th, u):
        """[log P(v_new) - log P(v_old)] at every thought (logit lens; None if a value is not a single token)."""
        a, b = single_ids(M.tok, u["v_new"]), single_ids(M.tok, u["v_old"])
        if not a or not b:
            return None
        lp = torch.log_softmax(th.float() @ W.T, dim=-1)
        return (torch.logsumexp(lp[:, a], 1) - torch.logsumexp(lp[:, b], 1)).tolist()
    return lens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--locs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lens", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="debug: first N units, output tagged _debug")
    ap.add_argument("--units_only", action="store_true", help="only compute / cache the both-correct units")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    torch.manual_seed(0)
    tag = f"{a.model}_{a.split}_s{a.shard}of{a.nshards}{'_debug' if a.limit else ''}"
    ucache = os.path.join(a.out, "units")
    M = freeze(load(MODELS[a.model]))
    units = D.both_correct_units(M, a.split, os.path.join(ucache, f"{a.model}_{a.split}.json"))
    n_bc = len(units)
    if a.units_only:
        print(json.dumps({"model": a.model, "split": a.split, "both_correct": n_bc}))
        return
    units = units[: a.limit][a.shard:: a.nshards]
    locs = a.locs.split(",")
    lens = lens_fn(M) if a.lens else None
    rows, vecs, s1_fail, s2_fail = [], {}, 0, 0
    t_start = time.time()
    for u in tqdm(units, desc=tag):
        item = Item(M, u["qQ"])
        pred0, _ = item.generate({})
        if pred0 != u["ans_old"]:  # S1: differentiable engine must reproduce the reference prediction
            s1_fail += 1
            continue
        cont = answer_cont(M, u["ans_new"])
        row = {"uid": u["uid"], "split": a.split, "kind": u["kind"], "ans_old": u["ans_old"], "ans_new": u["ans_new"], "res": {}}
        vecs[f"{u['uid']}|clean"] = item.z0.float().cpu().numpy().astype(np.float16)
        if lens is not None:
            itE = Item(M, u["qE"])
            row["lens_clean"], row["lens_natural"] = lens(item.z0, u), lens(itE.z0, u)
        for name in locs:
            L = loc_list(M, u, item, name)
            r = pgd_min_norm(item, L, cont)
            res = {"eps": r["eps"], "steps": r["steps"], "n_vec": len(L)}
            if r["eps"] is not None:
                gen, th = item.generate(r["delta"])
                res["gen"] = gen
                if gen != u["ans_new"]:  # S2
                    s2_fail += 1
                    res["eps"], res["s2_fail"] = None, True
                else:
                    for loc, d in r["delta"].items():  # S3
                        assert float(d.norm()) <= r["eps"] * float(item.clean_vec(loc).float().norm()) * 1.001 + 1e-6
                    res["rel_norm"] = [float(d.norm() / item.clean_vec(loc).float().norm()) for loc, d in r["delta"].items()]
                    res["abs_norm"] = [float(d.norm()) for d in r["delta"].values()]
                    vecs[f"{u['uid']}|{name}|th"] = th.float().cpu().numpy().astype(np.float16)
                    vecs[f"{u['uid']}|{name}|delta"] = torch.stack(list(r["delta"].values())).float().cpu().numpy()
                    if lens is not None:
                        res["lens"] = lens(th, u)
            g = torch.Generator().manual_seed(zlib.crc32(f"rand-{u['uid']}-{name}".encode()))
            rand = []
            for eps in EPS_GRID[::2]:  # random controls at the 7 coarse budgets
                pr, _ = item.generate(random_delta(item, L, eps, g))
                rand.append(pr)
            res["rand_pred"] = rand
            row["res"][name] = res
        rows.append(row)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"{tag}.jsonl"), "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    np.savez_compressed(os.path.join(a.out, f"{tag}_vecs.npz"), **vecs)
    info = {"model": a.model, "split": a.split, "both_correct": n_bc, "units": len(units), "attacked": len(rows),
            "S1_fail": s1_fail, "S2_fail": s2_fail, "locs": locs, "minutes": round((time.time() - t_start) / 60, 1)}
    json.dump(info, open(os.path.join(a.out, f"sanity_{tag}.json"), "w"), indent=1)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
