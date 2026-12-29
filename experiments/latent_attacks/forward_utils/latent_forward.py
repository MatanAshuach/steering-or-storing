"""Shared forward-pass utilities. Convention: thought t (1-based) is the vector fed at latent position s + t, where s is
the <start> position.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
CYBER = HERE.parent
PROJECT = CYBER.parent
REPO = PROJECT.parent
RESULTS = REPO / "results"
sys.path[:0] = [str(CYBER), str(PROJECT)]
from common import latent_readout as LR  # noqa: E402
from common.model_utils import COCONUT_DIR  # noqa: E402
from attack_engine.engine import Item, K  # noqa: E402
from attack_engine.model_loading import load_model  # noqa: E402

DTYPES = {"fp64": torch.float64, "fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


# ---------------------------------------------------------------- io

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False) + "\n")
    tmp.replace(path)


def gsm(split):
    return json.load(open(os.path.join(COCONUT_DIR, "data", f"gsm_{split}.json")))


def log(out, msg):
    line = f"[{__import__('datetime').datetime.now().isoformat(timespec='seconds')}] {msg}"
    print(line, flush=True)
    with open(Path(out) / "progress.log", "a") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------- models

def load(name="gpt2_coconut", device="cuda", dtype="fp32"):
    """Frozen latent model from the shared loaders, cast to `dtype` (CODI's projection is cast too)."""
    M = load_model(name, device=device)
    return cast(M, dtype, inplace=True)


def cast(M, dtype, inplace=False):
    """Copy of a LatentModel with every module in `dtype`. The embedding is the base model's own module."""
    M2 = M if inplace else copy.copy(M)
    if not inplace:
        M2.base_causallm = copy.deepcopy(M.base_causallm)
        M2.embedding = M2.base_causallm.get_input_embeddings()
        if getattr(M, "prj", None) is not None:
            M2.prj = copy.deepcopy(M.prj)
    M2.base_causallm.to(DTYPES[dtype])
    if getattr(M2, "prj", None) is not None:
        M2.prj.to(DTYPES[dtype])
    M2.dtype_name = dtype
    return M2


def body(M):
    """The transformer without the LM head (its last_hidden_state is hidden_states[-1], i.e. after the final norm)."""
    b = M.base_causallm
    return b.transformer if hasattr(b, "transformer") else b.model


def markers(M):
    if M.family == "coconut":
        return M.start_id, M.latent_id, M.end_id
    return M.bot_id, M.bot_id, M.eot_id


def layout(M, question, T=K):
    """Prompt ids with T latent placeholders, the <start> position s and the <end> position e."""
    first, ph, last = markers(M)
    q = M.question_ids(question)
    p = q + [first] + [ph] * T + [last]
    return p, len(q), len(p) - 1


def expand(past, B):
    return [(k.expand(B, *k.shape[1:]), v.expand(B, *v.shape[1:])) for k, v in past]


@torch.no_grad()
def prefix(M, question):
    """Question pass. Returns (past over positions [0, s], thought 1 [H], s, prompt ids for T = K)."""
    p, s, _ = layout(M, question)
    dev = M.base_causallm.device
    out = body(M)(inputs_embeds=M.embedding(torch.tensor([p[: s + 1]], device=dev)), use_cache=True)
    return LR.legacy(out.past_key_values), M.next_thought(out.last_hidden_state[:, -1])[0], s, p


def roll(M, past, pos0, z, n):
    """Feed the batch z [B, H] at position pos0, the produced thought at pos0 + 1, ... for n steps.
    Returns the produced thoughts [B, n, H] (thought t+1..t+n if z is thought t). Differentiable (no no_grad)."""
    B = z.shape[0]
    cache = expand(past, B) if past[0][0].shape[0] != B else past
    outs = []
    dev = z.device
    for i in range(n):
        o = body(M)(inputs_embeds=z.unsqueeze(1), past_key_values=cache, use_cache=True,
                    position_ids=torch.full((B, 1), pos0 + i, device=dev, dtype=torch.long))
        cache = LR.legacy(o.past_key_values)
        z = M.next_thought(o.last_hidden_state[:, -1])
        outs.append(z)
    return torch.stack(outs, 1)


@torch.no_grad()
def trajectory(M, question, T=K, z1=None):
    """Thoughts 1..T [T, H] of an unperturbed (or thought-1-replaced) run with T latent steps."""
    past, z, s, _ = prefix(M, question)
    z = z if z1 is None else z1.to(z)
    if T == 1:
        return z[None]
    return torch.cat([z[None], roll(M, past, s + 1, z[None], T - 1)[0]], 0)


@torch.no_grad()
def answer(M, question, Z):
    """Greedy readout after thoughts Z [T, H] (any T), mirroring Coconut.generate through the shared readout code."""
    p, s, e = layout(M, question, T=Z.shape[0])
    dev = M.base_causallm.device
    emb = M.embedding(torch.tensor([p], device=dev)).clone()
    emb[0, s + 1: s + 1 + Z.shape[0]] = Z.to(emb)
    return M.readout_generate(p, emb, LR.prefix_cache(M, emb, e))


# ---------------------------------------------------------------- plotting (dataviz reference palette, light mode)

PAL = dict(blue="#2a78d6", orange="#eb6834", aqua="#1baf7a", gray="#8b8a85", ink="#0b0b0b", ink2="#52514e",
           surface="#fcfcfb", grid="#e4e3df")


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": PAL["surface"], "axes.facecolor": PAL["surface"], "savefig.facecolor": PAL["surface"],
        "axes.edgecolor": PAL["grid"], "axes.labelcolor": PAL["ink2"], "xtick.color": PAL["ink2"],
        "ytick.color": PAL["ink2"], "text.color": PAL["ink"], "axes.grid": True, "grid.color": PAL["grid"],
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
        "font.size": 9, "axes.titlesize": 10, "legend.frameon": False, "figure.dpi": 140})
    return plt
