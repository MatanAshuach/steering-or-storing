"""GPT-2 Coconut on GSM8K with k = 0..6 thoughts; reference predictions and thoughts."""

import argparse
import glob
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import torch
import transformers
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.model_utils import (  # noqa: E402
    COCONUT_DIR, GSM_CKPT, MAX_NEW_TOKENS_GSM, generate_answer, load_coconut,
    prompt_ids, score_continuation,
)

CONDITIONS = [f"k{k}" for k in range(7)] + ["q_only"]
HERE = os.path.dirname(os.path.abspath(__file__))


def run_shard(model, tok, ids, split, out_dir, shard, nshards, limit=None):
    data = json.load(open(os.path.join(COCONUT_DIR, "data", f"gsm_{split}.json")))
    if limit:
        data = data[:limit]
    os.makedirs(out_dir, exist_ok=True)
    rows, latents6 = [], []
    my_idx = [i for i in range(len(data)) if i % nshards == shard]
    for idx in tqdm(my_idx, desc=f"{split} shard {shard}/{nshards}"):
        ex = data[idx]
        gold = ex["answer"].replace(",", "").strip()  # run.py
        row = {"idx": idx, "answer": gold, "n_gold_steps": len(ex["steps"])}
        for cond in CONDITIONS:
            k = 0 if cond == "q_only" else int(cond[1:])
            prompt = prompt_ids(tok, ids, ex["question"], k, markers=(cond != "q_only"))
            pred, generated = generate_answer(model, tok, prompt, max_new_tokens=MAX_NEW_TOKENS_GSM)
            row[cond] = {
                "pred": pred,
                "generated": generated,
                "gen_correct": pred == gold,
                "n_text_steps": generated.count("<<"),
                "n_gen_tokens": len(tok.encode(generated)),
            }
            if cond == "k6":
                _, lat = score_continuation(model, prompt, [ids["eos"]])
                latents6.append(lat.numpy())
        rows.append(row)
    with open(os.path.join(out_dir, f"per_example.shard{shard}of{nshards}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    np.save(os.path.join(out_dir, f"latents_k6.shard{shard}of{nshards}.npy"), np.stack(latents6).astype(np.float32))
    np.save(os.path.join(out_dir, f"idx.shard{shard}of{nshards}.npy"), np.array(my_idx))


def merge(out_dir):
    rows = []
    for p in sorted(glob.glob(os.path.join(out_dir, "per_example.shard*.jsonl"))):
        with open(p) as f:
            rows += [json.loads(l) for l in f]
    rows.sort(key=lambda r: r["idx"])
    assert [r["idx"] for r in rows] == list(range(len(rows))), "missing or duplicated examples"
    lat, idx = [], []
    for p in sorted(glob.glob(os.path.join(out_dir, "latents_k6.shard*.npy"))):
        lat.append(np.load(p))
        idx.append(np.load(p.replace("latents_k6.", "idx.")))
    lat, idx = np.concatenate(lat), np.concatenate(idx)
    np.save(os.path.join(out_dir, "latents_k6.npy"), lat[np.argsort(idx)])
    with open(os.path.join(out_dir, "per_example.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    n = len(rows)
    summary = {
        "n": n,
        "accuracy": {c: sum(r[c]["gen_correct"] for r in rows) / n for c in CONDITIONS},
        "mean_text_steps": {c: float(np.mean([r[c]["n_text_steps"] for r in rows])) for c in CONDITIONS},
    }
    t = {"both_correct": 0, "k6_only": 0, "k0_only": 0, "both_wrong": 0}
    for r in rows:
        a, b = r["k6"]["gen_correct"], r["k0"]["gen_correct"]
        t["both_correct" if a and b else "k6_only" if a else "k0_only" if b else "both_wrong"] += 1
    summary["k6_vs_k0_generation"] = t
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    for p in glob.glob(os.path.join(out_dir, "*.shard*")):
        os.remove(p)
    print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "valid"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    args = ap.parse_args()
    out_dir = os.path.join(args.out, args.split)
    if args.merge:
        merge(out_dir)
        return
    t0 = time.time()
    model, tok, ids = load_coconut(GSM_CKPT)
    run_shard(model, tok, ids, args.split, out_dir, args.shard, args.nshards, args.limit)
    info = {
        "checkpoint": GSM_CKPT, "split": args.split, "conditions": CONDITIONS,
        "shard": args.shard, "nshards": args.nshards, "limit": args.limit,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0), "python": platform.python_version(),
        "dtype": "float32", "decoding": f"greedy, max_new_tokens={MAX_NEW_TOKENS_GSM} (run.py, gsm)",
        "seed": 0, "runtime_sec": round(time.time() - t0, 1),
        "project_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip(),
        "coconut_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=COCONUT_DIR).stdout.strip(),
    }
    with open(os.path.join(out_dir, f"run_info.shard{args.shard}of{args.nshards}.json"), "w") as f:
        json.dump(info, f, indent=2)


if __name__ == "__main__":
    main()
