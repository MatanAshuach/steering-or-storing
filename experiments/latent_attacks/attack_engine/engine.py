"""Attack engine for every model in common/latent_models.py: perturbation locations, forward pass with fixed thoughts,
targeted L2 PGD on the budget grid.
"""

import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CYBER = os.path.join(HERE, "..")
ROOT = os.path.join(CYBER, "..")
sys.path.insert(0, ROOT)
from common import latent_readout as LR  # noqa: E402
from common.latent_models import K, load  # noqa: E402,F401

CHECKPOINTS = os.path.join(ROOT, "checkpoints")
MODELS = {  # short name -> common.latent_models.load kind
    "gpt2_coconut": "gpt2_coconut",
    "llama_coconut": "llama_coconut",
    "codi_gpt2": "codi_gpt2",
    "simcot_gpt2": f"codi_gpt2:{CHECKPOINTS}/simcot-gpt2-codi/model-00001-of-00001.safetensors",
}
EPS_GRID = [0.02, 0.03, 0.05, 0.07, 0.1, 0.14, 0.2, 0.28, 0.4, 0.57, 0.8, 1.13, 1.6]
EPS_CENSOR = 2.26  # one grid step above the largest budget: code for 'no success within the grid'


def freeze(M):
    for prm in M.base_causallm.parameters():
        prm.requires_grad_(False)
    if getattr(M, "prj", None) is not None:
        for prm in M.prj.parameters():
            prm.requires_grad_(False)
    return M


class Item:
    """A prompt with its fixed layout and clean reference quantities."""

    def __init__(self, M, question, k=K):
        self.M = M
        if k == K:
            self.p = M.prompt(question)
            self.s, self.lat, self.e = M.positions(self.p)
        else:  # k = 0 run (question route only): question + <start>/<bot> + <end>/<eot>
            first = M.start_id if M.family == "coconut" else M.bot_id
            last = M.end_id if M.family == "coconut" else M.eot_id
            self.p = M.question_ids(question) + [first, last]
            self.s, self.lat, self.e = len(self.p) - 2, [], len(self.p) - 1
        dev = M.base_causallm.device
        with torch.no_grad():
            self.emb0 = M.embedding(torch.tensor([self.p], device=dev)).detach()
        self._z0 = None

    @property
    def z0(self):
        """Clean thoughts (computed lazily)."""
        if self._z0 is None and self.lat:
            with torch.no_grad():
                self._z0 = self.thoughts({})[0].detach()
        return self._z0

    def clean_vec(self, loc):
        return self.z0[loc[1] - 1] if loc[0] == "th" else self.emb0[0, loc[1]]

    def thoughts(self, delta):
        """Thought vectors (as fed at the latent positions) under perturbation delta. Differentiable."""
        M, base = self.M, self.M.base_causallm
        emb = self.emb0
        ins = [(loc[1], d) for loc, d in delta.items() if loc[0] == "in"]
        if ins:
            emb = emb.clone()
            for j, d in ins:
                emb[0, j] = emb[0, j] + d.to(emb)
        out = base(inputs_embeds=emb[:, : self.s + 1], use_cache=True, output_hidden_states=True)
        past, z = out.past_key_values, M.next_thought(out.hidden_states[-1][:, -1])
        th = []
        for u in range(1, K + 1):
            d = delta.get(("th", u))
            if d is not None:
                z = z + d.to(z)
            th.append(z.view(-1))
            if u == K:
                break
            out = base(inputs_embeds=z.view(1, 1, -1), past_key_values=past,
                       position_ids=torch.tensor([[self.lat[u - 1]]], device=emb.device), use_cache=True, output_hidden_states=True)
            past, z = out.past_key_values, M.next_thought(out.hidden_states[-1][:, -1])
        return torch.stack(th), emb

    def full_emb(self, delta, th=None, emb=None):
        if th is None:
            th, emb = self.thoughts(delta) if self.lat else (None, self._in_emb(delta))
        if self.lat:
            emb = emb.clone()
            emb[0, self.lat] = th.to(emb)
        return emb, th

    def _in_emb(self, delta):
        emb = self.emb0.clone()
        for loc, d in delta.items():
            if loc[0] == "in":
                emb[0, loc[1]] = emb[0, loc[1]] + d.to(emb)
        return emb

    def target_logits(self, delta, cont):
        """Logits at the positions that predict cont (teacher forcing), under delta. Differentiable."""
        emb, th = self.full_emb(delta)
        x = torch.cat([emb, self.M.embedding(torch.tensor([cont[:-1]], device=emb.device)).to(emb)], dim=1)
        logits = self.M.base_causallm(inputs_embeds=x).logits[0, self.e: self.e + len(cont)]
        return logits.float(), th

    @torch.no_grad()
    def generate(self, delta):
        emb, th = self.full_emb(delta)
        cache = LR.prefix_cache(self.M, emb, self.e)
        return self.M.readout_generate(self.p, emb, cache), th


def answer_cont(M, ans):
    return M.answer_ids(ans)


def greedy_match(logits, cont):
    return bool((logits.argmax(-1) == torch.tensor(cont, device=logits.device)).all())


def pgd_min_norm(item, locs, cont, steps=20, grid=EPS_GRID, check_every=5, ref=None):
    """Targeted (minimise the cross-entropy of cont) L2 PGD (Madry et al. 2018; normalised-gradient steps of
    2.5*radius/steps, projection to the ball) over a geometric grid of relative budgets.
    Search: the even-indexed grid budgets are tried in increasing order, each warm-started from the previous failed
    iterate; at the first success the skipped budget just below is tried too (from the same warm start). This gives
    the same eps* resolution as sweeping the full grid with ~half the steps.
    Returns dict(eps = smallest grid budget at which the PGD iterate satisfies the success test, or None; delta; steps).
    Success test: teacher-forced greedy match of cont, identical to greedy decoding producing cont; callers confirm
    with real generation."""
    dev = item.emb0.device
    ref = ref or {loc: item.clean_vec(loc).float() for loc in locs}  # budgets are relative to these vectors
    tgt = torch.tensor(cont, device=dev)
    ce = torch.nn.CrossEntropyLoss(reduction="sum")

    def run(eps, init):
        delta = {loc: init[loc].clone().requires_grad_(True) for loc in locs}
        rad = {loc: eps * float(ref[loc].norm()) for loc in locs}
        with torch.no_grad():
            for loc in locs:
                dn = delta[loc].norm()
                if dn > rad[loc]:
                    delta[loc] *= rad[loc] / dn
        alpha = {loc: 2.5 * rad[loc] / steps for loc in locs}
        for it in range(1, steps + 1):
            loss = ce(item.target_logits(delta, cont)[0], tgt)
            grads = torch.autograd.grad(loss, [delta[loc] for loc in locs])
            with torch.no_grad():
                for loc, g in zip(locs, grads):
                    n = g.norm()
                    if n > 0:
                        delta[loc] -= alpha[loc] * g / n
                    dn = delta[loc].norm()
                    if dn > rad[loc]:
                        delta[loc] *= rad[loc] / dn
            if it % check_every == 0 or it == steps:
                with torch.no_grad():
                    if greedy_match(item.target_logits(delta, cont)[0], cont):
                        return True, {loc: d.detach().clone() for loc, d in delta.items()}, it
        return False, {loc: d.detach().clone() for loc, d in delta.items()}, steps

    warm = {loc: torch.zeros_like(ref[loc]) for loc in locs}
    total = 0
    for i in range(0, len(grid), 2):
        ok, d, st = run(grid[i], warm)
        total += st
        if ok:
            if i > 0:
                ok2, d2, st2 = run(grid[i - 1], warm)
                total += st2
                if ok2:
                    return {"eps": grid[i - 1], "delta": d2, "steps": total}
            return {"eps": grid[i], "delta": d, "steps": total}
        warm = d
    return {"eps": None, "delta": warm, "steps": total}


def random_delta(item, locs, eps, gen):
    out = {}
    for loc in locs:
        v = item.clean_vec(loc).float()
        r = torch.randn(v.shape, generator=gen).to(v.device)
        out[loc] = r / r.norm() * eps * v.norm()
    return out
