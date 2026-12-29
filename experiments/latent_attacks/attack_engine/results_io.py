"""Read the sharded outputs of attack_engine.attack_runner."""

import glob
import json
import os
import re

import numpy as np

CYBER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ATTACK_DIRS = {"c1": os.environ.get("CYBER_C1_DIR", os.path.join(CYBER, "gpt2_coconut_attacks", "results"))}  # env: smoke tests only
PAT = re.compile(r"^(?P<model>.+)_(?P<split>test|valid)_s(?P<i>\d+)of(?P<n>\d+)\.jsonl$")


def shard_files(d, model, split):
    out = []
    for f in sorted(glob.glob(os.path.join(d, f"{model}_{split}_s*of*.jsonl"))):
        m = PAT.match(os.path.basename(f))
        if m and m.group("model") == model and m.group("split") == split:
            out.append(f)
    if out:
        n = int(PAT.match(os.path.basename(out[0])).group("n"))
        assert len(out) == n, f"incomplete shards for {model} {split}: {len(out)}/{n}"
    return out


def load_rows(d, model, split):
    return [json.loads(l) for f in shard_files(d, model, split) for l in open(f)]


class Vecs:
    """Lazy access to the saved vectors of all shards: v[uid|loc|th], v[uid|clean], v[uid|loc|delta]."""

    def __init__(self, d, model, split):
        self.files = [np.load(f.replace(".jsonl", "_vecs.npz")) for f in shard_files(d, model, split)]
        self.index = {k: i for i, z in enumerate(self.files) for k in z.files}

    def __contains__(self, k):
        return k in self.index

    def __getitem__(self, k):
        return self.files[self.index[k]][k].astype(np.float32)
