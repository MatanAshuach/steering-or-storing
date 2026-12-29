"""First-step edits on a seeded subset of GSM8K-Aug training questions (DAS training data).

python make_train_pairs.py  -> data/edits_train.json
"""

import json
import os
import sys

import numpy as np
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "input_edits"))
from common.model_utils import COCONUT_DIR, MODEL_ID  # noqa: E402
from make_edits import find_edits  # noqa: E402

N_QUESTIONS, SEED = 10000, 22


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    data = json.load(open(os.path.join(COCONUT_DIR, "data", "gsm_train.json")))
    idxs = sorted(int(i) for i in np.random.default_rng(SEED).choice(len(data), N_QUESTIONS, replace=False))
    rows, reasons = [], {}
    for idx in idxs:
        edits, why = find_edits(data[idx], tok, f"train-{idx}")
        reasons[why] = reasons.get(why, 0) + 1
        rows.append({"idx": idx, "n_steps": len(data[idx]["steps"]), "edits": edits, "status": why})
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    json.dump(rows, open(os.path.join(HERE, "data", "edits_train.json"), "w"))
    cnt = {k: sum(k in r["edits"] for r in rows) for k in ["E1", "E2"]}
    print(json.dumps({"split": "train", "n": len(rows), "status": reasons, "edits": cnt}))


if __name__ == "__main__":
    main()
