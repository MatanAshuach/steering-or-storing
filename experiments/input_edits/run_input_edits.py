"""Run GPT-2 Coconut on each question and its edited versions; record thoughts, answers and correctness.

python run_input_edits.py --split test [--limit N]
Output: results/raw_<split>.jsonl, results/thoughts_<split>.npz
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from common.model_utils import (  # noqa: E402
    COCONUT_DIR, GSM_CKPT, MAX_NEW_TOKENS_GSM, answer_ids, generate_answer, load_coconut, prompt_ids,
    score_continuation,
)

EXP3 = os.path.join(HERE, "..", "reference_predictions", "results")
K = 6


def single_ids(tok, v):
    return sorted({e[0] for s in (v, " " + v) for e in [tok.encode(s)] if len(e) == 1})


def lens_scores(logp, tok, values):
    """logp: [6, V] log-softmax of the thoughts. Returns {value: [6 floats] or None} (logsumexp over its single-token ids)."""
    out = {}
    for v in values:
        if v is None or v in out:
            continue
        ids = single_ids(tok, v)
        out[v] = torch.logsumexp(logp[:, ids], dim=1).tolist() if ids else None
    return out


@torch.no_grad()
def run_one(model, tok, ids, W, question, gold):
    prompt = prompt_ids(tok, ids, question, K)
    _, lat = score_continuation(model, prompt, answer_ids(tok, gold, ids["eos"]))
    lat = lat.float()
    logp = torch.log_softmax(lat.cuda() @ W.T, dim=-1)
    pred6, _ = generate_answer(model, tok, prompt, max_new_tokens=MAX_NEW_TOKENS_GSM)
    pred0, _ = generate_answer(model, tok, prompt_ids(tok, ids, question, 0), max_new_tokens=MAX_NEW_TOKENS_GSM)
    top5 = torch.topk(logp, 5, dim=-1).indices.tolist()
    return prompt, lat.numpy(), logp, pred6, pred0, top5


def decoys(v):
    x = int(v)
    return [str(x + d) for d in (-2, -1, 1, 2) if x + d >= 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    torch.manual_seed(0)
    model, tok, ids = load_coconut(GSM_CKPT)
    W = model.base_causallm.lm_head.weight.detach().float()
    data = json.load(open(os.path.join(COCONUT_DIR, "data", f"gsm_{a.split}.json")))
    edits = json.load(open(os.path.join(HERE, "data", f"edits_{a.split}.json")))
    exp3 = [json.loads(l) for l in open(os.path.join(EXP3, a.split, "per_example.jsonl"))]
    ref_lat = np.load(os.path.join(EXP3, a.split, "latents_k6.npy"))
    todo = [r for r in edits if r["edits"]][: a.limit]
    rows, thoughts = [], {}
    max_s1 = 0.0
    for r in tqdm(todo, desc=a.split):
        idx, ex = r["idx"], data[r["idx"]]
        e3 = exp3[idx]
        assert e3["idx"] == idx
        gold = ex["answer"].replace(",", "").strip()
        p0, lat0, logp0, pred6, pred0, top0 = run_one(model, tok, ids, W, ex["question"], gold)
        d = float(np.abs(lat0 - ref_lat[idx]).max())
        max_s1 = max(max_s1, d)
        assert d < 1e-4, f"S1 failed at {idx}: {d}"
        assert pred6 == e3["k6"]["pred"] and pred0 == e3["k0"]["pred"], f"S2 failed at {idx}"
        k6c, k0c = e3["k6"]["gen_correct"], e3["k0"]["gen_correct"]
        group = "LI" if k6c and k0c else "LD" if k6c else "LH" if k0c else "BW"
        thoughts[f"{idx}_orig"] = lat0.astype(np.float16)
        for kind, ed in r["edits"].items():
            j = ed["step"] - 1
            vals = [ed["old_results"][0], ed["new_results"][0], ed["old_results"][1], ed["new_results"][1],
                    ed["old_answer"], ed["new_answer"]] + decoys(ed["new_results"][j])
            p1, lat1, logp1, epred6, epred0, top1 = run_one(model, tok, ids, W, ed["question"], ed["new_answer"])
            assert len(p1) == len(p0)
            diff = [i for i in range(len(p0)) if p0[i] != p1[i]]
            s0, s1 = ed["token_span"]
            assert diff and min(diff) >= s0 and max(diff) < s1, f"S3 failed at {idx} {kind}"  # BOS-free: same offsets
            l2 = (np.linalg.norm(lat1 - lat0, axis=1) / np.linalg.norm(lat0, axis=1)).tolist()
            cos = (1 - (lat1 * lat0).sum(1) / (np.linalg.norm(lat1, axis=1) * np.linalg.norm(lat0, axis=1))).tolist()
            rows.append({
                "split": a.split, "idx": idx, "kind": kind, "step": ed["step"], "n_steps": r["n_steps"],
                "group": group, "k6_correct_orig": k6c, "decodable": ed["decodable"],
                "old_num": ed["old_num"], "new_num": ed["new_num"],
                "v1_old": ed["old_results"][0], "v1_new": ed["new_results"][0],
                "v2_old": ed["old_results"][1], "v2_new": ed["new_results"][1],
                "ans_old": ed["old_answer"], "ans_new": ed["new_answer"],
                "decoys": decoys(ed["new_results"][j]),
                "lens_orig": lens_scores(logp0, tok, vals), "lens_edit": lens_scores(logp1, tok, vals),
                "top5_orig": top0, "top5_edit": top1,
                "D_l2": l2, "D_cos": cos,
                "pred6_orig": pred6, "pred0_orig": pred0, "pred6_edit": epred6, "pred0_edit": epred0,
            })
            thoughts[f"{idx}_{kind}"] = lat1.astype(np.float16)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    tag = f"{a.split}{'_debug' if a.limit else ''}"
    with open(os.path.join(HERE, "results", f"raw_{tag}.jsonl"), "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    np.savez_compressed(os.path.join(HERE, "results", f"thoughts_{tag}.npz"), **thoughts)
    print(json.dumps({"split": a.split, "questions": len(todo), "edits": len(rows), "S1_max_abs": max_s1,
                      "S1": "passed", "S2": "passed", "S3": "passed"}))


if __name__ == "__main__":
    main()
