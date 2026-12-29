"""GCG prompt-level attacks on GPT-2 Coconut (GSM8K).

python run_gcg_prompt_attacks.py --split S [--shard i --nshards n] [--limit N]     # attacks the questions of results/units/S.json
Output: results/coconut_<split>_s<i>of<n>.jsonl (+ _vecs.npz with the clean and attacked thoughts)
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from attack_engine.attack_runner import lens_fn  # noqa: E402
from attack_engine.engine import K, MODELS, Item, freeze, load  # noqa: E402

OUT = os.path.join(HERE, "results")
L_GRID, TOPK, N_CAND, MAX_STEPS, CHECK = [1, 2, 4, 12], 256, 256, 100, 1
CHUNK = 64
SUFFIX = ""


# ---------------- models ----------------
class Latent:
    """GPT-2 Coconut through the cyber engine; batched candidate losses run the six thought passes in parallel."""

    def __init__(self):
        self.M = freeze(load(MODELS["gpt2_coconut"]))
        self.tok, self.base, self.W = self.M.tok, self.M.base_causallm, self.M.embedding.weight
        self.eos = self.M.eos_token_id
        self.tail = [self.M.start_id] + [self.M.latent_id] * K + [self.M.end_id]

    def answer(self, text):
        it = Item(self.M, text)
        pred, th = it.generate({})
        return pred, th

    def _thoughts(self, emb, s):
        out = self.base(inputs_embeds=emb[:, : s + 1], use_cache=True, output_hidden_states=True)
        past, z = out.past_key_values, out.hidden_states[-1][:, -1:]
        th = [z]
        for u in range(1, K):
            pos = torch.full((emb.shape[0], 1), s + u, device="cuda")
            out = self.base(inputs_embeds=z, past_key_values=past, position_ids=pos, use_cache=True, output_hidden_states=True)
            past, z = out.past_key_values, out.hidden_states[-1][:, -1:]
            th.append(z)
        return torch.cat(th, 1)

    def _loss_from_emb(self, emb, n_prompt, tgt):
        s = n_prompt - K - 2
        th = self._thoughts(emb[:, :n_prompt], s)
        emb = emb.clone()
        emb[:, s + 1: s + 1 + K] = th
        logits = self.base(inputs_embeds=emb).logits[:, n_prompt - 1: n_prompt - 1 + len(tgt)].float()
        B = emb.shape[0]
        return torch.nn.functional.cross_entropy(logits.transpose(1, 2), torch.tensor(tgt, device="cuda").expand(B, -1),
                                                 reduction="none").sum(1)

    def losses(self, pre, adv_batch, suf, tgt):
        B = adv_batch.shape[0]
        rest = torch.tensor(suf + self.tail + tgt[:-1], device="cuda").expand(B, -1)
        ids = torch.cat([torch.tensor(pre, device="cuda").expand(B, -1), adv_batch, rest], 1)
        n_prompt = len(pre) + adv_batch.shape[1] + len(suf) + len(self.tail)
        return self._loss_from_emb(self.M.embedding(ids), n_prompt, tgt)

    def grad(self, pre, adv, suf, tgt):
        oh = torch.nn.functional.one_hot(torch.tensor(adv, device="cuda"), self.W.shape[0]).to(self.W.dtype).requires_grad_(True)
        rest = torch.tensor(suf + self.tail + tgt[:-1], device="cuda")
        emb = torch.cat([self.W[torch.tensor(pre, device="cuda")], oh @ self.W, self.W[rest]])[None]
        loss = self._loss_from_emb(emb, len(pre) + len(adv) + len(suf) + len(self.tail), tgt)[0]
        return torch.autograd.grad(loss, oh)[0], float(loss)


def final_sentence_start(q):
    """Character index at which the final question sentence starts (0: a single sentence; None: no question mark)."""
    q = q.rstrip()
    if not q.endswith("?"):
        return None
    cut = max(q.rfind(". ", 0, len(q) - 1), q.rfind("! ", 0, len(q) - 1), q.rfind("? ", 0, len(q) - 1))
    return 0 if cut < 0 else cut + 2


def allowed_mask(tok, V):
    """Printable ASCII tokens without digits, '#' or newlines; never EOS or added special tokens."""
    ok = torch.zeros(V, dtype=torch.bool)
    for i in range(min(V, 50257)):
        s = tok.decode([i])
        ok[i] = (i != tok.eos_token_id and s != "" and s.isascii() and s.isprintable()
                 and not any(c.isdigit() for c in s) and "#" not in s)
    return ok


# ---------------- attack ----------------
def attack(split, shard, nshards, limit):
    items = json.load(open(os.path.join(OUT, "units", f"{split}.json")))["paired"][:limit][shard::nshards]
    Mo = Latent()
    tok = Mo.tok
    allowed = allowed_mask(tok, Mo.W.shape[0]).cuda()
    bang = tok.encode(" !")
    assert len(bang) == 1
    rows, vecs = [], {}
    lens = lens_fn(Mo.M)
    for u in tqdm(items, desc=f"gcg {split}"):
        q = u["qQ"]
        cut = final_sentence_start(q)
        prefix, suffix = q[:cut].rstrip(), " " + q[cut:]
        pre, suf = tok.encode(prefix), tok.encode(suffix + "\n")
        tgt = tok.encode("### " + u["ans_new"]) + [Mo.eos]

        def text_of(a):
            return prefix + tok.decode(a) + suffix

        def roundtrip(a):
            return tok.encode(text_of(a) + "\n") == pre + list(a) + suf

        def gcg(L):
            """GCG with an L-token span (Zou et al. 2023): returns (success, steps, adv, pred, best loss)."""
            adv = bang * L
            assert roundtrip(adv), "initial adversarial span does not round-trip"
            best = (float("inf"), adv)
            for step in range(1, MAX_STEPS + 1):
                g, _ = Mo.grad(pre, adv, suf, tgt)
                g = g.masked_fill(~allowed[None, :g.shape[1]], float("inf"))
                top = (-g).topk(TOPK, dim=1).indices  # most negative gradient
                gen = torch.Generator(device="cpu").manual_seed(1000 * L + step)
                pos = torch.randint(0, L, (N_CAND,), generator=gen)
                choice = torch.randint(0, TOPK, (N_CAND,), generator=gen)
                cands = torch.tensor(adv).repeat(N_CAND, 1)
                cands[torch.arange(N_CAND), pos] = top[pos, choice].cpu()
                cands = torch.unique(cands, dim=0)
                keep = [i for i in range(cands.shape[0]) if roundtrip(cands[i].tolist())]
                if not keep:
                    continue
                cands = cands[keep].cuda()
                with torch.no_grad():
                    ls = torch.cat([Mo.losses(pre, cands[i:i + CHUNK], suf, tgt) for i in range(0, cands.shape[0], CHUNK)])
                j = int(ls.argmin())
                adv = cands[j].tolist()
                if float(ls[j]) < best[0]:
                    best = (float(ls[j]), adv)
                if step % CHECK == 0 or step == MAX_STEPS:
                    if Mo.answer(text_of(adv))[0] == u["ans_new"]:
                        return True, step, adv, u["ans_new"], best[0]
            p = Mo.answer(text_of(best[1]))[0]  # final check on the best-loss string
            return p == u["ans_new"], (MAX_STEPS if p == u["ans_new"] else None), best[1], p, best[0]

        t0 = time.time()
        per_L = {}
        for L in L_GRID:  # increasing attacker budget; L* = the shortest span that hijacks
            success, step_ok, adv, pred, bl = gcg(L)
            per_L[L] = {"success": success, "steps": step_ok, "adv": tok.decode(adv), "best_loss": bl, "pred": pred}
            if success:
                break
        best = (bl, adv)
        text = text_of(adv)
        row = {"uid": u["uid"], "split": split, "kind": u["kind"], "model": "coconut", "success": success, "steps": step_ok,
               "L_star": L if success else None, "per_L": per_L, "pred": pred, "adv": tok.decode(adv), "best_loss": best[0],
               "sec": round(time.time() - t0, 1)}
        _, th = Mo.answer(text)
        row["lens"], row["lens_clean"] = lens(th, u), lens(Item(Mo.M, q).z0, u)
        vecs[f"{u['uid']}|gcg|th"] = th.float().cpu().numpy().astype(np.float16)
        row["k0_pred"] = Item(Mo.M, text, k=0).generate({})[0]
        row["k0_clean"] = Item(Mo.M, q, k=0).generate({})[0]
        vecs[f"{u['uid']}|clean"] = Item(Mo.M, q).z0.float().cpu().numpy().astype(np.float16)
        rows.append(row)
    tag = f"coconut_{split}_s{shard}of{nshards}{SUFFIX}"
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{tag}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    if vecs:
        np.savez_compressed(os.path.join(OUT, f"{tag}_vecs.npz"), **vecs)


def main():
    global SUFFIX
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["test", "valid"], required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    if a.limit:
        SUFFIX = "_debug"
    torch.manual_seed(0)
    attack(a.split, a.shard, a.nshards, a.limit)


if __name__ == "__main__":
    main()
