"""Units: first-step and later-step edits answered correctly by the model in both versions."""

import json
import os
import zlib

import numpy as np
import torch

from .engine import ROOT

E14 = os.path.join(ROOT, "input_edits")
COCONUT_DATA = os.path.join(ROOT, "..", "coconut", "data")


def gsm(split):
    return json.load(open(os.path.join(COCONUT_DATA, f"gsm_{split}.json")))


def edit_pairs(split):
    data = gsm(split)
    out = []
    for r in json.load(open(os.path.join(E14, "data", f"edits_{split}.json"))):
        ex = data[r["idx"]]
        for kind, ed in r["edits"].items():
            out.append({"split": split, "uid": f"{split}-{r['idx']}-{kind}", "idx": r["idx"], "kind": kind,
                        "qQ": ex["question"], "qE": ed["question"], "gold": ex["answer"].replace(",", "").strip(),
                        "ans_old": ed["old_answer"], "ans_new": ed["new_answer"], "step": ed["step"],
                        "v_old": ed["old_results"][ed["step"] - 1], "v_new": ed["new_results"][ed["step"] - 1],
                        "decodable": ed.get("decodable")})
    return out


def operand_span(M, qQ, qE):
    """Prompt positions where Q and E differ (the edited operand's tokens); None if not a clean same-length edit."""
    pQ, pE = M.prompt(qQ), M.prompt(qE)
    if len(pQ) != len(pE):
        return None
    d = [i for i in range(len(pQ)) if pQ[i] != pE[i]]
    if not d or d[-1] - d[0] + 1 != len(d) or d[-1] >= M.positions(pQ)[0]:
        return None
    return d


@torch.no_grad()
def both_correct_units(M, split, cache_path=None):
    """Units with an aligned edit where pred(Q) = old answer and pred(E) = new answer (no-grad reference engine)."""
    if cache_path and os.path.exists(cache_path):
        return json.load(open(cache_path))
    from common import latent_readout as LR
    preds, keep = {}, []

    def pred(q):
        if q not in preds:
            p = M.prompt(q)
            s, lat, e = M.positions(p)
            z = M.thoughts(p)
            emb = LR.embeds(M, p, z, lat)
            preds[q] = M.readout_generate(p, emb, LR.prefix_cache(M, emb, e))
        return preds[q]

    for u in edit_pairs(split):
        sp = operand_span(M, u["qQ"], u["qE"])
        if sp is None:
            continue
        if pred(u["qQ"]) == u["ans_old"] and pred(u["qE"]) == u["ans_new"] and u["ans_old"] != u["ans_new"]:
            keep.append(dict(u, op_span=sp))
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        json.dump(keep, open(cache_path, "w"))
    return keep


def subsample(units, n, seed_key):
    """Seeded subsample of up to n units, balanced over E1 / E2 as far as possible."""
    if n is None or len(units) <= n:
        return units
    rng = np.random.default_rng(zlib.crc32(seed_key.encode()))
    by = {k: [u for u in units if u["kind"] == k] for k in ("E1", "E2")}
    half = n // 2
    take = {k: min(len(v), half) for k, v in by.items()}
    rest = n - sum(take.values())
    for k in take:
        extra = min(rest, len(by[k]) - take[k])
        take[k] += extra
        rest -= extra
    out = []
    for k, v in by.items():
        idx = sorted(rng.choice(len(v), take[k], replace=False))
        out += [v[i] for i in idx]
    return out


def ctx_position(M, u, seed_key):
    """A seeded random non-numeric question token position outside the operand span (control location)."""
    p = M.prompt(u["qQ"])
    s = M.positions(p)[0]
    bad = set(u["op_span"])
    ok = [j for j in range(1, s) if j not in bad and not any(ch.isdigit() for ch in M.tok.decode([p[j]]))
          and M.tok.decode([p[j]]).strip()]
    rng = np.random.default_rng(zlib.crc32(seed_key.encode()))
    return int(ok[int(rng.integers(len(ok)))])
