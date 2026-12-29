"""Random perturbations of each thought and their propagation to later thoughts and the answer.

python run_random_perturbations.py --model gpt2_coconut|llama_coconut|codi_gpt2 --split S [--shard i --nshards n] [--limit N]
Output: results/<model>_<split>_s<i>of<n>.jsonl
"""

import argparse
import json
import os
import sys
import zlib

import torch
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from attack_engine import data as D  # noqa: E402
from attack_engine import results_io as IO  # noqa: E402
from attack_engine.engine import K, MODELS, Item, answer_cont, freeze, load  # noqa: E402

OUT = os.path.join(HERE, "results")
EPS, TS, N_DIR, JAC_TS, N_POW = [0.01, 0.03, 0.1, 0.3], [1, 2, 3, 4, 5], 4, [1, 2, 4], 15
CAP = {"test": 120, "valid": 80}
SUFFIX = ""


def logp_and_ok(item, delta, cont):
    lg, th = item.target_logits(delta, cont)
    lp = torch.log_softmax(lg, -1)[torch.arange(len(cont)), torch.tensor(cont, device=lg.device)].sum()
    ok = bool((lg.argmax(-1) == torch.tensor(cont, device=lg.device)).all())
    return float(lp), ok, th


def rel_dev(th, z0):
    return ((th.float() - z0.float()).norm(dim=1) / z0.float().norm(dim=1)).tolist()


def sigma_max(item, t):
    """Top singular value of d z_6 / d z_t (relative units) by power iteration: J v by central finite differences
    (step 1e-3 * ||z_t||; 1e-2 for bfloat16 models), J^T w by one backward pass (double backward is not available
    with SDPA attention)."""
    z0 = item.z0
    x0 = z0[t - 1].float().detach()
    h = (1e-2 if z0.dtype == torch.bfloat16 else 1e-3) * float(x0.norm())

    def f(x):
        th, _ = item.thoughts({("th", t): (x - x0).to(z0.dtype)})
        return th[K - 1].float()

    g = torch.Generator().manual_seed(t)
    v = torch.randn(x0.shape, generator=g).to(x0.device)
    v = v / v.norm()
    s = 0.0
    for _ in range(N_POW):
        with torch.no_grad():
            Jv = (f(x0 + h * v) - f(x0 - h * v)) / (2 * h)
        x = x0.clone().requires_grad_(True)
        JtJv = torch.autograd.grad(f(x), x, grad_outputs=Jv)[0]
        s = float(Jv.norm())
        n = JtJv.norm()
        if n == 0:
            break
        v = (JtJv / n).detach()
    return s * float(x0.norm()) / float(z0[K - 1].float().norm())


def main():
    global SUFFIX
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    if a.limit:
        SUFFIX = "_debug"
    torch.manual_seed(0)
    M = freeze(load(MODELS[a.model]))
    units = D.both_correct_units(M, a.split, os.path.join(OUT, "units", f"{a.model}_{a.split}.json"))
    units = D.subsample(units, CAP[a.split], f"c5-{a.model}-{a.split}")[: a.limit][a.shard:: a.nshards]
    V = IO.Vecs(IO.ATTACK_DIRS["c1"], "gpt2_coconut", a.split) if a.model == "gpt2_coconut" else None
    rows = []
    for u in tqdm(units, desc=f"c5 {a.model} {a.split}"):
        item = Item(M, u["qQ"])
        cont = answer_cont(M, u["ans_old"])
        lp0, ok0, _ = logp_and_ok(item, {}, cont)
        row = {"uid": u["uid"], "split": a.split, "kind": u["kind"], "lp0": lp0, "ok0": ok0, "rand": {}, "adv": {}, "inp": {}, "jac": {}}
        g = torch.Generator().manual_seed(zlib.crc32(u["uid"].encode()))
        with torch.no_grad():
            for t in TS:
                zt = item.z0[t - 1].float()
                dirs = []
                for _ in range(N_DIR):
                    r = torch.randn(zt.shape, generator=g).to(zt.device)
                    dirs.append(r / r.norm())
                adv_dir = None
                if V is not None and f"{u['uid']}|th{t}|delta" in V:
                    dv = torch.tensor(V[f"{u['uid']}|th{t}|delta"][0], device=zt.device)
                    adv_dir = dv / dv.norm()
                for eps in EPS:
                    res = []
                    for dvec in dirs:
                        lp, ok, th = logp_and_ok(item, {("th", t): dvec * eps * zt.norm()}, cont)
                        res.append({"dlp": lp - lp0, "ok": ok, "dev": rel_dev(th, item.z0)})
                    row["rand"][f"{t}|{eps}"] = res
                    if adv_dir is not None:
                        lp, ok, th = logp_and_ok(item, {("th", t): adv_dir * eps * zt.norm()}, cont)
                        row["adv"][f"{t}|{eps}"] = {"dlp": lp - lp0, "ok": ok, "dev": rel_dev(th, item.z0)}
            for eps in EPS:  # input (operand embeddings) as reference
                res = []
                for _ in range(N_DIR):
                    delta = {}
                    for j in u["op_span"]:
                        e = item.emb0[0, j].float()
                        r = torch.randn(e.shape, generator=g).to(e.device)
                        delta[("in", j)] = r / r.norm() * eps * e.norm()
                    lp, ok, th = logp_and_ok(item, delta, cont)
                    res.append({"dlp": lp - lp0, "ok": ok, "dev": rel_dev(th, item.z0)})
                row["inp"][str(eps)] = res
        for t in JAC_TS:
            row["jac"][str(t)] = sigma_max(item, t)
        rows.append(row)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{a.model}_{a.split}_s{a.shard}of{a.nshards}{SUFFIX}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
