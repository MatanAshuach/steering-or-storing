"""Thought swap: replace all thoughts of each question by those of another question and record the effect on accuracy.

python run_thought_swap.py --model KIND --split {test,valid} --tag NAME [--limit N]
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
from common import latent_readout as LR  # noqa: E402
from common.latent_models import load  # noqa: E402
from common.model_utils import COCONUT_DIR  # noqa: E402


def load_data(split):
    path = os.path.join(COCONUT_DIR, "data", f"gsm_{split}.json")
    return [{"question": d["question"], "answer": d["answer"].replace(",", "").strip()} for d in json.load(open(path))]


def derangement(n, seed=37):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    while (perm == np.arange(n)).any():
        perm = rng.permutation(n)
    return perm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    torch.manual_seed(0)
    M = load(a.model)
    data = load_data(a.split)[: a.limit]
    perm = derangement(len(data))
    prompts = [M.prompt(d["question"]) for d in data]
    with torch.no_grad():
        Z = [M.thoughts(p).cpu() for p in tqdm(prompts, desc=f"{a.tag} thoughts")]
    rows = []
    for i, d in enumerate(tqdm(data, desc=f"{a.tag} swap")):
        p, j = prompts[i], int(perm[i])
        s, lat, e = M.positions(p)
        gold = M.answer_ids(d["answer"])
        alt = M.answer_ids(data[j]["answer"])
        r = {"i": i, "donor": j, "gold": d["answer"], "donor_gold": data[j]["answer"]}
        with torch.no_grad():
            for name, z in [("orig", Z[i]), ("swap", Z[j])]:
                emb = LR.embeds(M, p, z.cuda(), lat)
                c = LR.prefix_cache(M, emb, e)
                r[f"pred_{name}"] = M.readout_generate(p, emb, c)
                r[f"lp_gold_{name}"] = LR.readout_logprob(M, emb, c, gold)
                r[f"lp_alt_{name}"] = LR.readout_logprob(M, emb, c, alt)
        rows.append(r)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    tag = f"{a.tag}_{a.split}{'_debug' if a.limit else ''}"
    with open(os.path.join(HERE, "results", f"raw_{tag}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    s0 = {"model": a.model, "task": "gsm", "split": a.split, "n": len(rows),
          "accuracy": 100 * float(np.mean([r["pred_orig"] == r["gold"] for r in rows]))}
    json.dump(s0, open(os.path.join(HERE, "results", f"s0_{tag}.json"), "w"), indent=1)
    print(json.dumps(s0))


if __name__ == "__main__":
    main()
