"""Llama-3.2-1B Coconut: DAS subspaces over consecutive thoughts and their interchange accuracy.

  python run_llama_window_das.py fit --name t1|w12|w123|t1_r32|w12_rand|w123_rand [--limit N]
Outputs: results/llama_window_das/{code_<name>.pt,code_<name>.json,iia_<name>.jsonl}
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CYBER = HERE.parent
sys.path[:0] = [str(CYBER / "llama_das_and_attacks")]
import run_llama_das_and_attacks as R27  # noqa: E402  (model, pair loading, prepared(), DAS constants; unchanged)

C = R27.C
OUT = Path(os.environ.get("C42_OUT", C.RESULTS / "llama_window_das"))
EPOCHS, LR, ACCUM = 4, R27.LR, R27.ACCUM
CONFIGS = {  # name: (positions, rank per position, trained)
    "t1": ([1], 16, True), "w12": ([1, 2], 16, True), "w123": ([1, 2, 3], 16, True),
    "t1_r32": ([1], 32, True), "w12_rand": ([1, 2], 16, False), "w123_rand": ([1, 2, 3], 16, False),
}


class Window:
    """Per-position orthonormal rotations; the window's thoughts are replaced, later thoughts recomputed."""

    def __init__(self, positions, rank, hid, dev, seed=None):
        self.positions, self.rank, self.dev = positions, rank, dev
        if seed is None:
            sys.path.insert(0, str(C.PROJECT / "gpt2_coconut_das"))
            import run_das
            run_das.H = hid
            self.rot = run_das.Rot(positions, rank).to(dev)
            self.trained = True
        else:
            g = torch.Generator().manual_seed(seed)
            self.Ws = {t: torch.linalg.qr(torch.randn(hid, rank, generator=g))[0].T.to(dev) for t in positions}
            self.rot, self.trained = None, False

    def W(self, t):
        return self.rot.W(t) if self.trained else self.Ws[t]

    def parameters(self):
        return self.rot.parameters()

    def delta(self, ex):
        """{("th", t): projected displacement} for every window position."""
        return {("th", t): ((ex["zE"][t - 1] - ex["zQ"][t - 1]) @ self.W(t).T) @ self.W(t) for t in self.positions}

    def state(self):
        return {k: v.detach().cpu() for k, v in (self.rot.state_dict().items() if self.trained else
                                                 {f"rand_{t}": w for t, w in self.Ws.items()}.items())}

    def matrices(self):
        return {t: self.W(t).detach().cpu() for t in self.positions}

    def orth_err(self):
        return max(float((self.W(t) @ self.W(t).T - torch.eye(self.rank, device=self.dev)).abs().max()) for t in self.positions)


def logits(ex, win):
    return ex["item"].target_logits(win.delta(ex), ex["cont"].tolist())[0]


def iia_rows(exs, win):
    out = []
    with torch.no_grad():
        for e in exs:
            ok = bool((logits(e, win).argmax(-1) == e["cont"]).all())
            out.append(dict(idx=e["idx"], correct=ok))
    return out


def cmd_fit(a):
    positions, rank, trained = CONFIGS[a.name]
    M, hid = R27.model()
    tr, dev = R27.load_pairs()
    tr_p, dev_p = R27.prepared(M, tr[: a.limit]), R27.prepared(M, dev[: a.limit])
    seed = None if trained else (4200 + 10 * len(positions) + rank)
    win = Window(positions, rank, hid, R27.DEV, seed)
    log = []
    if trained:
        torch.manual_seed(42)
        opt = torch.optim.Adam(win.parameters(), lr=LR)
        ce = torch.nn.CrossEntropyLoss()
        rng = np.random.default_rng(42)
        best = (-1.0, None, -1)
        for ep in range(1, (EPOCHS if not a.limit else 1) + 1):
            opt.zero_grad()
            tot = 0.0
            order = rng.permutation(len(tr_p))
            for k, i in enumerate(order):
                loss = ce(logits(tr_p[i], win), tr_p[i]["cont"]) / ACCUM
                loss.backward()
                tot += float(loss) * ACCUM
                if (k + 1) % ACCUM == 0 or k + 1 == len(order):
                    opt.step()
                    opt.zero_grad()
                if k % 200 == 0:
                    C.log(OUT, f"{a.name} ep{ep} {k}/{len(order)} loss {tot / (k + 1):.3f}")
            rows = iia_rows(dev_p, win)
            d = float(np.mean([r["correct"] for r in rows]))
            log.append(dict(epoch=ep, train_loss=tot / len(tr_p), dev_iia=d))
            C.log(OUT, f"{a.name} ep{ep} dev IIA {d:.3f}")
            if d > best[0]:
                best = (d, {k_: v.clone() for k_, v in win.rot.state_dict().items()}, ep)
        win.rot.load_state_dict(best[1])
    rows = iia_rows(dev_p, win)
    with torch.no_grad():
        zero_ok = float(np.mean([e["item"].generate({})[0] == e["ans_old"] for e in dev_p]))
        captured = {str(t): float(np.median([
            float((((e["zE"][t - 1] - e["zQ"][t - 1]) @ win.W(t).T) @ win.W(t)).norm() /
                  (e["zE"][t - 1] - e["zQ"][t - 1]).norm()) ** 2 for e in dev_p])) for t in positions}
    info = dict(name=a.name, positions=positions, rank=rank, trained=trained, seed=seed,
                dev_iia=float(np.mean([r["correct"] for r in rows])), selected_epoch=(best[2] if trained else None),
                log=log, n_train=len(tr_p), n_dev=len(dev_p), orth_err=win.orth_err(),
                zero_reproduces_clean=zero_ok, captured_displacement_share=captured, hidden=hid)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(dict(W={str(k): v for k, v in win.matrices().items()}, positions=positions, rank=rank, info=info),
               OUT / f"code_{a.name}.pt")
    C.atomic_json(OUT / f"code_{a.name}.json", info)
    with open(OUT / f"iia_{a.name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({k: info[k] for k in ["name", "dev_iia", "orth_err", "n_train", "n_dev", "captured_displacement_share"]}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit"])
    ap.add_argument("--name", choices=sorted(CONFIGS), required=True)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cmd_fit(a)


if __name__ == "__main__":
    main()
