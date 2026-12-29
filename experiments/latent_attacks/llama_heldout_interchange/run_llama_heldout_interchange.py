"""Llama-3.2-1B Coconut: DAS interchange accuracy on held-out test and validation edits (descriptive).

  python run_llama_heldout_interchange.py dev   [--limit N] [--shard i --nshards n]   # sanity: teacher-forced IIA on DAS dev pairs
  python run_llama_heldout_interchange.py units [--limit N] [--shard i --nshards n]   # main: test + valid E1 units
  python run_llama_heldout_interchange.py summary
Outputs: results/llama_heldout_interchange/
"""
import argparse
import json
import os
import sys
import zlib
from pathlib import Path

os.environ.setdefault("C27_DEVICE", "cpu")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "llama_das_and_attacks"), str(HERE.parent)]
import run_llama_das_and_attacks as R27  # noqa: E402
import torch  # noqa: E402
import numpy as np  # noqa: E402

C, Item = R27.C, R27.Item
OUT = Path(os.environ.get("C54_OUT", C.RESULTS / "llama_heldout_interchange"))
OUT.mkdir(parents=True, exist_ok=True)


def load():
    M, hid = R27.model()
    ck = torch.load(R27.OUT / "das_llama.pt", weights_only=False)
    W, t = ck["W"].float(), ck["t"]
    assert t == 1 and W.shape == (16, hid), (t, W.shape)
    return M, hid, W, t


def rand_W(hid, uid):
    g = torch.Generator().manual_seed(54_000 + zlib.crc32(uid.encode()) % 1_000_000)
    return torch.linalg.qr(torch.randn(hid, 16, generator=g))[0].T.contiguous()  # [16, hid], orthonormal rows


def run_unit(M, W, t, qQ, qE, ans_new, Wr=None):
    it, itE = Item(M, qQ), Item(M, qE)
    zQ, zE = it.z0.detach(), itE.z0.detach()
    cont = M.answer_ids(ans_new)
    out = {}
    for name, B in [("das", W)] + ([("rand", Wr)] if Wr is not None else []):
        d = ((zE[t - 1] - zQ[t - 1]) @ B.T) @ B
        lg = it.target_logits({("th", t): d}, cont)[0]
        out[f"{name}_tf"] = bool((lg.argmax(-1) == torch.tensor(cont)).all())
        out[f"{name}_gen"] = it.generate({("th", t): d})[0] == ans_new
    return it, out


def cmd_dev(a):
    M, hid, W, t = load()
    dev = R27.load_pairs()[1][a.shard::a.nshards][: a.limit]
    rows = []
    with torch.no_grad():
        for n, p in enumerate(dev):
            _, o = run_unit(M, W, t, p["qQ"], p["qE"], p["ans_new"])
            rows.append(dict(idx=p["idx"], **o))
            if n % 20 == 0:
                C.log(OUT, f"dev s{a.shard}: {n + 1}/{len(dev)}")
    tag = f"dev_s{a.shard}of{a.nshards}" + (f"_lim{a.limit}" if a.limit else "")
    with open(OUT / f"{tag}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(tag, "n", len(rows), "das_tf", np.mean([r["das_tf"] for r in rows]), "das_gen", np.mean([r["das_gen"] for r in rows]))


def cmd_units(a):
    M, hid, W, t = load()
    U = []
    for s in ["test", "valid"]:
        U += [u for u in json.load(open(R27.OUT / "units" / f"{s}.json")) if u["kind"] == "E1"]
    U = U[a.shard::a.nshards][: a.limit]
    rows = []
    with torch.no_grad():
        for n, u in enumerate(U):
            it, o = run_unit(M, W, t, u["qQ"], u["qE"], u["ans_new"], rand_W(hid, u["uid"]))
            o["clean_ok"] = it.generate({})[0] == u["ans_old"]
            rows.append(dict(uid=u["uid"], split=u["split"], **o))
            if n % 20 == 0:
                C.log(OUT, f"units s{a.shard}: {n + 1}/{len(U)}")
    tag = f"units_s{a.shard}of{a.nshards}" + (f"_lim{a.limit}" if a.limit else "")
    with open(OUT / f"{tag}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(tag, "n", len(rows), {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ("uid", "split")})


def boot(x, B=10_000, seed=54):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), len(x)]


def cmd_summary(a):
    import glob
    res = {}
    for kind in ["dev", "units"]:
        R = [json.loads(l) for f in sorted(glob.glob(str(OUT / f"{kind}_s*of*.jsonl"))) if "_lim" not in f for l in open(f)]
        if not R:
            continue
        keys = [k for k in R[0] if k.endswith("_tf") or k.endswith("_gen")]
        res[kind] = {k: boot([r[k] for r in R]) for k in keys}
        if kind == "units":
            for s in ["test", "valid"]:
                res[f"units_{s}"] = {k: boot([r[k] for r in R if r["split"] == s]) for k in keys}
            res["units_clean_ok"] = {k: boot([r[k] for r in R if r["clean_ok"]]) for k in keys}
            res["clean_ok_rate"] = float(np.mean([r["clean_ok"] for r in R]))
    C.atomic_json(OUT / "summary.json", res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dev", "units", "summary"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    {"dev": cmd_dev, "units": cmd_units, "summary": cmd_summary}[a.cmd](a)
