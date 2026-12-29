"""Run GPT-2 Coconut on every training edit pair and keep the thoughts of pairs answered correctly in both versions.

python run_train_pairs.py [--limit N]
Output: data/train_pairs.jsonl (all pairs, with predictions), data/train_thoughts.npz (both-correct pairs only)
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
from common.model_utils import COCONUT_DIR, GSM_CKPT, answer_ids, load_coconut, prompt_ids  # noqa: E402

K = 6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    torch.manual_seed(0)
    model, tok, ids = load_coconut(GSM_CKPT)
    eos = ids["eos"]
    data = json.load(open(os.path.join(COCONUT_DIR, "data", "gsm_train.json")))
    rows_in = [r for r in json.load(open(os.path.join(HERE, "data", "edits_train.json"))) if r["edits"]][: a.limit]
    out, th = [], {}

    def run(question, ans):
        p = prompt_ids(tok, ids, question, K)
        z = LR.thoughts(model, p, answer_ids(tok, ans, eos))
        s, lat, e = LR.positions(p, ids)
        emb = LR.embeds(model, p, z, lat)
        return z, LR.readout_generate(model, tok, p, emb, LR.prefix_cache(model, emb, e))

    for r in tqdm(rows_in, desc="train pairs"):
        idx, ex = r["idx"], data[r["idx"]]
        gold = ex["answer"].replace(",", "").strip()
        zQ, predQ = run(ex["question"], gold)
        for kind, ed in r["edits"].items():
            zE, predE = run(ed["question"], ed["new_answer"])
            bc = predQ == ed["old_answer"] and predE == ed["new_answer"]
            out.append({"idx": idx, "kind": kind, "n_steps": r["n_steps"], "ans_old": ed["old_answer"], "ans_new": ed["new_answer"],
                        "v1_old": ed["old_results"][0], "v1_new": ed["new_results"][0], "v2_old": ed["old_results"][1],
                        "v2_new": ed["new_results"][1], "pred_Q": predQ, "pred_E": predE, "both_correct": bc})
            if bc:
                th[f"{idx}_Q"] = zQ.numpy()
                th[f"{idx}_{kind}"] = zE.numpy()
    tag = "_debug" if a.limit else ""
    with open(os.path.join(HERE, "data", f"train_pairs{tag}.jsonl"), "w") as f:
        for row in out:
            f.write(json.dumps(row) + "\n")
    np.savez_compressed(os.path.join(HERE, "data", f"train_thoughts{tag}.npz"), **th)
    print(json.dumps({"pairs": len(out), "both_correct": sum(x["both_correct"] for x in out),
                      "E1_both_correct": sum(x["both_correct"] and x["kind"] == "E1" for x in out),
                      "E2_both_correct": sum(x["both_correct"] and x["kind"] == "E2" for x in out)}))


if __name__ == "__main__":
    main()
