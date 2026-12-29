"""Distributed alignment search (DAS) on GPT-2 Coconut thoughts: training on training-split pairs and evaluation on test
and validation edits.

  python run_das.py train --config das_t2_r4      # train one subspace on the train-split pairs (dev selection)
  python run_das.py eval  --split test           # evaluate every trained subspace and the controls
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import orthogonal
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "input_edits"))
from common import latent_readout as LR  # noqa: E402
from common.model_utils import (  # noqa: E402
    COCONUT_DIR, GSM_CKPT, MAX_NEW_TOKENS_GSM, answer_ids, generate_answer, load_coconut, prompt_ids,
)
from run_input_edits import lens_scores, single_ids  # noqa: E402

E14 = os.path.join(ROOT, "input_edits")
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "results")
K, H = 6, 768
CONFIGS = {  # name: (mode, positions, rank, edit kinds)
    "das_t2_r1": ("prop", [2], 1, ["E1"]), "das_t2_r4": ("prop", [2], 4, ["E1"]),
    "das_t2_r16": ("prop", [2], 16, ["E1"]), "das_t2_r64": ("prop", [2], 64, ["E1"]),
    "das_t3_r16": ("prop", [3], 16, ["E1"]), "das_t1_r16": ("prop", [1], 16, ["E1"]),
}
EPOCHS, LR_, ACCUM, DEV_FRAC = 4, 1e-3, 16, 0.1
SUFFIX = ""  # "_debug" in smoke tests (debug data files, 1 epoch, separate model dir)


class Rot(nn.Module):
    """One orthonormal-row map R_t (r × H) per intervened thought."""

    def __init__(self, positions, r):
        super().__init__()
        self.positions = list(positions)
        self.maps = nn.ModuleDict({str(t): orthogonal(nn.Linear(H, r, bias=False)) for t in self.positions})

    def W(self, t):
        return self.maps[str(t)].weight  # [r, H], orthonormal rows

    def apply(self, t, zb, zs):
        W = self.W(t)
        return zb + ((zs - zb) @ W.T) @ W


class RandRot:
    """Untrained seeded random orthonormal subspace of the same rank (control)."""

    def __init__(self, positions, r, seed):
        g = torch.Generator().manual_seed(seed)
        self.Ws = {t: torch.linalg.qr(torch.randn(H, r, generator=g))[0].T.cuda() for t in positions}

    def apply(self, t, zb, zs):
        W = self.Ws[t]
        return zb + ((zs - zb) @ W.T) @ W


class Full:
    def apply(self, t, zb, zs):
        return zs


class Zero:
    def apply(self, t, zb, zs):
        return zb


def prop_thoughts(model, p, zQ, lat, t, zt):
    """Thoughts after intervening on thought t (value zt): thoughts 1..t-1 = Q's, t = zt, t+1..6 recomputed.
    Differentiable in zt. Returns (list of 6 thought vectors, past cache up to and including position lat[5]-1)."""
    base = model.base_causallm
    emb = LR.embeds(model, p, zQ, lat)
    past = tuple(LR.prefix_cache(model, emb, lat[t - 1]))
    th = [zQ[u - 1].cuda() for u in range(1, t)] + [zt]
    z = zt
    for u in range(t, K):  # feed thought u at its position -> thought u+1
        out = base(inputs_embeds=z.view(1, 1, -1), past_key_values=past, position_ids=torch.tensor([[lat[u - 1]]], device="cuda"),
                   output_hidden_states=True, use_cache=True)
        past = tuple(LR.legacy(out.past_key_values))
        z = out.hidden_states[-1][0, -1]
        th.append(z)
    return th, past


def answer_logits_prop(model, p, lat, e, th, past, cont):
    """Feed thought 6, <end> and the answer tokens on the cache; logits that predict cont."""
    x = torch.cat([th[5].view(1, 1, -1), model.embedding(torch.tensor([[p[e]] + cont[:-1]], device="cuda"))], dim=1)
    pos = torch.arange(lat[5], lat[5] + x.shape[1], device="cuda").unsqueeze(0)
    out = model.base_causallm(inputs_embeds=x, past_key_values=past, position_ids=pos)
    return out.logits[0, 1:]


def logits_for(model, ex, rot, cfg):
    t = cfg[1][0]
    p, lat, e, zQ, zE = ex["p"], ex["lat"], ex["e"], ex["zQ"], ex["zE"]
    zt = rot.apply(t, zQ[t - 1].cuda(), zE[t - 1].cuda())
    th, past = prop_thoughts(model, p, zQ, lat, t, zt)
    return answer_logits_prop(model, p, lat, e, th, past, ex["cont"])


def load_train(tok, ids, kinds):
    data = json.load(open(os.path.join(COCONUT_DIR, "data", "gsm_train.json")))
    edits = {r["idx"]: r for r in json.load(open(os.path.join(DATA, "edits_train.json")))}
    th = np.load(os.path.join(DATA, f"train_thoughts{SUFFIX}.npz"))
    exs = []
    for r in map(json.loads, open(os.path.join(DATA, f"train_pairs{SUFFIX}.jsonl"))):
        if not r["both_correct"] or r["kind"] not in kinds:
            continue
        p = prompt_ids(tok, ids, data[r["idx"]]["question"], K)
        s, lat, e = LR.positions(p, ids)
        exs.append({"idx": r["idx"], "p": p, "lat": lat, "e": e, "zQ": torch.from_numpy(th[f"{r['idx']}_Q"]),
                    "zE": torch.from_numpy(th[f"{r['idx']}_{r['kind']}"]), "cont": answer_ids(tok, r["ans_new"], ids["eos"])})
    qs = sorted({x["idx"] for x in exs})
    dev_q = set(int(q) for q in np.random.default_rng(22).choice(qs, max(1, int(DEV_FRAC * len(qs))), replace=False))
    return [x for x in exs if x["idx"] not in dev_q], [x for x in exs if x["idx"] in dev_q]


def train(name):
    cfg = CONFIGS[name]
    mode, P, r, kinds = cfg
    torch.manual_seed(22)
    model, tok, ids = load_coconut(GSM_CKPT)
    for prm in model.parameters():
        prm.requires_grad_(False)
    tr, dev = load_train(tok, ids, kinds)
    rot = Rot(P, r).cuda()
    opt = torch.optim.Adam(rot.parameters(), lr=LR_)
    ce = nn.CrossEntropyLoss()
    rng = np.random.default_rng(22)
    log, best = [], (-1.0, None, -1)

    def dev_iia():
        with torch.no_grad():
            hit = [bool((logits_for(model, ex, rot, cfg).argmax(-1) == torch.tensor(ex["cont"], device="cuda")).all()) for ex in dev]
        return float(np.mean(hit))

    for ep in range(1, (1 if SUFFIX else EPOCHS) + 1):
        order = rng.permutation(len(tr))
        tot, opt_steps = 0.0, 0
        opt.zero_grad()
        for k, i in enumerate(tqdm(order, desc=f"{name} ep{ep}")):
            ex = tr[i]
            loss = ce(logits_for(model, ex, rot, cfg).float(), torch.tensor(ex["cont"], device="cuda")) / ACCUM
            loss.backward()
            tot += float(loss) * ACCUM
            if (k + 1) % ACCUM == 0 or k + 1 == len(order):
                opt.step()
                opt.zero_grad()
                opt_steps += 1
        d = dev_iia()
        log.append({"config": name, "epoch": ep, "train_loss": tot / len(tr), "dev_iia": d, "n_train": len(tr), "n_dev": len(dev)})
        print(json.dumps(log[-1]))
        if d > best[0]:
            best = (d, {k_: v.detach().clone() for k_, v in rot.state_dict().items()}, ep)
    rot.load_state_dict(best[1])
    for t in P:  # S4: orthonormal rows
        W = rot.W(t).detach()
        assert (W @ W.T - torch.eye(r, device=W.device)).abs().max() < 1e-4, "S4"
    os.makedirs(os.path.join(OUT, f"models{SUFFIX}"), exist_ok=True)
    torch.save({"config": name, "cfg": cfg, "state": rot.state_dict(), "selected_epoch": best[2], "dev_iia": best[0]},
               os.path.join(OUT, f"models{SUFFIX}", f"{name}.pt"))
    with open(os.path.join(OUT, f"train_log{SUFFIX}.jsonl"), "a") as f:
        for row in log:
            f.write(json.dumps(row) + "\n")
        f.write(json.dumps({"config": name, "selected_epoch": best[2], "dev_iia": best[0]}) + "\n")


def number_subspace(model, tok, k=200):
    """Top-k right singular directions of the unembedding rows of single-token numbers 0..999."""
    W = model.base_causallm.lm_head.weight.detach().float()
    rows = sorted({i for n in range(1000) for i in single_ids(tok, str(n))})
    _, _, Vt = torch.linalg.svd(W[rows], full_matrices=False)
    return Vt[:k]  # [k, H]


def evaluate(split, limit=None):
    from common.patch_coconut import PatchCoconut  # needs the coconut/ submodule
    torch.manual_seed(0)
    model, tok, ids = load_coconut(GSM_CKPT)
    eos = ids["eos"]
    data = json.load(open(os.path.join(COCONUT_DIR, "data", f"gsm_{split}.json")))
    edits = {r["idx"]: r for r in json.load(open(os.path.join(E14, "data", f"edits_{split}.json")))}
    raw14 = [json.loads(l) for l in open(os.path.join(E14, "results", f"raw_{split}.jsonl"))]
    units = [r for r in raw14 if r["kind"] == "E1" and r["pred6_orig"] == r["ans_old"] and r["pred6_edit"] == r["ans_new"]][:limit]
    trained = {}
    for name, cfg in CONFIGS.items():
        f = os.path.join(OUT, f"models{SUFFIX}", f"{name}.pt")
        if os.path.exists(f):
            ck = torch.load(f, map_location="cuda", weights_only=False)
            rot = Rot(cfg[1], cfg[2]).cuda()
            rot.load_state_dict(ck["state"])
            rot.eval()
            trained[name] = rot
    interventions = {name: (CONFIGS[name][1][0], rot) for name, rot in trained.items()}  # name: (thought, subspace)
    for r in [1, 4, 16, 64]:
        interventions[f"rand_t2_r{r}"] = (2, RandRot([2], r, 1000 + r))
    interventions["rand_t3_r16"] = (3, RandRot([3], 16, 2016))
    interventions["full_t2"] = (2, Full())
    model.__class__ = PatchCoconut
    model.patch = None
    W_lm = model.base_causallm.lm_head.weight.detach().float()
    Vnum = number_subspace(model, tok)
    align = {}
    for name, rot in trained.items():
        align[name] = {t: float((((rot.W(t).detach() @ Vnum.T) ** 2).sum(1)).mean()) for t in CONFIGS[name][1]}
    rows, excluded, n_s = [], [], 0
    for u in tqdm(units, desc=f"eval {split}"):
        ex, ed = data[u["idx"]], edits[u["idx"]]["edits"][u["kind"]]
        p, pE = prompt_ids(tok, ids, ex["question"], K), prompt_ids(tok, ids, ed["question"], K)
        aQ, aE = answer_ids(tok, u["ans_old"], eos), answer_ids(tok, u["ans_new"], eos)
        zQ, zE = LR.thoughts(model, p, aQ), LR.thoughts(model, pE, aE)
        s, lat, e = LR.positions(p, ids)
        values = [u["v1_old"], u["v1_new"], u["v2_old"], u["v2_new"]]

        def readout(th):
            emb = LR.embeds(model, p, torch.stack([x.detach().float().cpu() for x in th]), lat)
            return LR.readout_generate(model, tok, p, emb, LR.prefix_cache(model, emb, e))

        def lens(th):
            logp = torch.log_softmax(torch.stack([x.detach().float() for x in th]).cuda() @ W_lm.T, dim=-1)
            return lens_scores(logp, tok, values)

        with torch.no_grad():
            th0, _ = prop_thoughts(model, p, zQ, lat, 2, Zero().apply(2, zQ[1].cuda(), zE[1].cuda()))
            if readout(th0) != u["pred6_orig"]:  # S1
                excluded.append([u["idx"], u["kind"]])
                continue
            if n_s < 30:
                assert max(float((th0[i].float().cpu() - zQ[i]).abs().max()) for i in range(K)) < 1e-3, "S1 thoughts"
                model.patch = {2: zE[1].cuda()}
                ref, _ = generate_answer(model, tok, p, max_new_tokens=MAX_NEW_TOKENS_GSM)
                model.patch = None
                thf, _ = prop_thoughts(model, p, zQ, lat, 2, zE[1].cuda())
                assert readout(thf) == ref, "S2"
                n_s += 1
            lens0 = lens(th0)
            out = {}
            for name, (t, rot) in interventions.items():
                th, _ = prop_thoughts(model, p, zQ, lat, t, rot.apply(t, zQ[t - 1].cuda(), zE[t - 1].cuda()))
                out[name] = {"pred": readout(th), "lens": lens(th) if name.endswith(("t2_r4", "t2_r16", "t2_r1", "t2_r64")) or name == "full_t2" else None}
        rows.append({"split": split, "idx": u["idx"], "kind": u["kind"], "group": u["group"], "ans_old": u["ans_old"],
                     "ans_new": u["ans_new"], "values": values, "lens0": lens0, "runs": out})
    assert len(excluded) <= 0.02 * max(1, len(units)), f"S1: {len(excluded)} of {len(units)}"
    tag = f"{split}{'_debug' if limit else ''}"
    with open(os.path.join(OUT, f"eval_{tag}.jsonl"), "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    info = {"split": split, "units": len(units), "S1_excluded": excluded, "S1_S2_units": n_s, "trained": sorted(trained),
            "alignment_with_number_unembedding_top200": align, "random_alignment_baseline": 200 / H}
    json.dump(info, open(os.path.join(OUT, f"sanity_{tag}.json"), "w"), indent=1)
    print(json.dumps(info))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "eval"])
    ap.add_argument("--config")
    ap.add_argument("--split")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    global SUFFIX
    SUFFIX = "_debug" if a.debug else ""
    if a.stage == "train":
        train(a.config)
    else:
        evaluate(a.split, a.limit)


if __name__ == "__main__":
    main()
