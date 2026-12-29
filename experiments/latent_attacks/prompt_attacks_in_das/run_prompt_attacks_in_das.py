"""Thought changes caused by the stored GCG spans and by matched random spans.

  python run_prompt_attacks_in_das.py [--shard i --nshards n] [--limit N]
Outputs: results/prompt_attacks_in_das/{units_s<i>of<n>.jsonl, deltas_s<i>of<n>.npz}
"""
import argparse
import glob
import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CYBER = HERE.parent
sys.path[:0] = [str(CYBER / "gcg_prompt_attacks"), str(CYBER / "number_lexicon"), str(CYBER / "forward_utils")]
import run_gcg_prompt_attacks as R4  # noqa: E402  (C4's span placement and allowed token set)
from lexicon import span_violates, token_blocked  # noqa: E402  (no number or quantity words)
import latent_forward as C  # noqa: E402
from attack_engine.engine import Item  # noqa: E402

OUT = Path(os.environ.get("C43_OUT", C.RESULTS / "prompt_attacks_in_das"))
C4_RES = CYBER / "gcg_prompt_attacks/results"
DEV = os.environ.get("C43_DEVICE", "cpu")
K_RAND = 8


def c4_units():
    """Successful C4 Coconut attacks with their question text (C4's own unit files)."""
    rows = [json.loads(l) for f in sorted(glob.glob(str(C4_RES / "coconut_*_s*of*.jsonl"))) if "_debug" not in f for l in open(f)]
    q = {u["uid"]: u["qQ"] for s in ["test", "valid"] for u in json.load(open(C4_RES / "units" / f"{s}.json"))["paired"]}
    stored = {}
    for f in sorted(glob.glob(str(C4_RES / "coconut_*_s*of*_vecs.npz"))):
        if "_debug" in f:
            continue
        with np.load(f) as z:
            stored.update({k: z[k] for k in z.files})
    return [dict(r, qQ=q[r["uid"]]) for r in rows if r["success"]], stored


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    rows, stored = c4_units()
    todo = rows[a.shard::a.nshards][: a.limit]
    M = C.load("gpt2_coconut", DEV, "fp32")
    tok = M.tok
    V = M.embedding.weight.shape[0]
    allowed = [i for i in torch.nonzero(R4.allowed_mask(tok, V)).flatten().tolist() if not token_blocked(tok.decode([i]))]
    out, deltas = [], {}
    for n, r in enumerate(todo):
        q = r["qQ"]
        cut = R4.final_sentence_start(q)
        prefix, suffix = q[:cut].rstrip(), " " + q[cut:]
        pre, suf = tok.encode(prefix), tok.encode(suffix + "\n")
        L = r["L_star"]
        with torch.no_grad():
            clean = Item(M, q)
            z_clean = clean.z0.detach().double().cpu()
            pred_clean = clean.generate({})[0]
            att = Item(M, prefix + r["adv"] + suffix)
            z_gcg = att.z0.detach().double().cpu()
            pred_gcg = att.generate({})[0]
            st = torch.as_tensor(stored[f"{r['uid']}|clean"].astype(np.float64))
            g1 = float(((z_clean - st).norm(dim=-1) / z_clean.norm(dim=-1)).max())
            rec = dict(uid=r["uid"], qid=r["uid"].rsplit("-", 1)[0], split=r["split"], kind=r["kind"], L=L, adv=r["adv"],
                       payload_clean=not span_violates(r["adv"]), target=r["pred"], pred_clean=pred_clean, pred_gcg=pred_gcg,
                       reproduces=pred_gcg == r["pred"], g1_rel_err=g1, z2_norm=float(z_clean[1].norm()),
                       gcg_norms=(z_gcg - z_clean).norm(dim=-1).tolist(), rand=[])
            deltas[f"{r['uid']}|gcg"] = (z_gcg[1] - z_clean[1]).numpy()
            rng = np.random.default_rng(zlib.crc32(f"c43-{r['uid']}".encode()))
            for k in range(K_RAND):
                for _ in range(1000):
                    ids = [int(x) for x in rng.choice(allowed, L)]
                    span = tok.decode(ids)
                    if tok.encode(prefix + span + suffix + "\n") == pre + ids + suf and not span_violates(span):
                        break
                else:
                    raise RuntimeError(f"no valid random span for {r['uid']}")
                it = Item(M, prefix + span + suffix)
                z = it.z0.detach().double().cpu()
                rec["rand"].append(dict(span=span, pred=it.generate({})[0], norms=(z - z_clean).norm(dim=-1).tolist()))
                deltas[f"{r['uid']}|rand{k}"] = (z[1] - z_clean[1]).numpy()
        out.append(rec)
        C.log(OUT, f"c43 s{a.shard}: {n + 1}/{len(todo)}")
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"s{a.shard}of{a.nshards}"
    with open(OUT / f"units_{tag}.jsonl", "w") as f:
        for rec in out:
            f.write(json.dumps(rec) + "\n")
    np.savez_compressed(OUT / f"deltas_{tag}.npz", **deltas)


if __name__ == "__main__":
    main()
