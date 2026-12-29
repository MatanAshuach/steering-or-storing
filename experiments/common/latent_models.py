"""Loaders for the latent reasoners: GPT-2 Coconut, Llama-3.2-1B Coconut, CODI-GPT-2 and SIM-CoT (CODI-GPT-2 checkpoint)."""

import os
import sys

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")  # common/ -> experiments
sys.path.insert(0, ROOT)
from common.model_utils import MODEL_ID  # noqa: E402  (also puts the coconut/ submodule on sys.path)

CK = os.path.join(ROOT, "checkpoints")
K = 6


class LatentModel:
    """Thin uniform interface. kind in {gpt2_coconut, llama_coconut, codi_gpt2}."""

    def __init__(self, kind, base, tok, embedding, eos_ids, extra):
        self.kind, self.base_causallm, self.tok, self.embedding = kind, base, tok, embedding
        self.family = "coconut" if "coconut" in kind else "codi"
        self.eos_ids = set(eos_ids)
        self.eos_token_id = min(eos_ids)
        self.__dict__.update(extra)

    # ---------------- prompts ----------------
    def question_ids(self, q):
        if self.family == "coconut":
            return self.tok.encode(q + "\n", add_special_tokens=True)
        return self.tok.encode(q.strip().replace("  ", " "), add_special_tokens=True)

    def prompt(self, q):
        if self.family == "coconut":
            return self.question_ids(q) + [self.start_id] + [self.latent_id] * K + [self.end_id]
        return self.question_ids(q) + [self.bot_id] + [self.bot_id] * K + [self.eot_id]  # latent placeholders = bot

    def positions(self, p):
        start = len(p) - K - 2
        assert p[start] == (self.start_id if self.family == "coconut" else self.bot_id)
        assert p[-1] == (self.end_id if self.family == "coconut" else self.eot_id)
        return start, list(range(start + 1, start + 1 + K)), len(p) - 1

    def answer_ids(self, ans):
        if self.family == "coconut":
            return self.tok.encode("### " + ans, add_special_tokens=False) + [self.eos_token_id]
        return self.tok.encode("The answer is: " + ans, add_special_tokens=False) + [self.eos_token_id]

    # ---------------- thoughts ----------------
    def next_thought(self, h):
        return self.prj(h) if self.family == "codi" else h

    @torch.no_grad()
    def thoughts(self, p, ctx_thoughts=None, t=None, zt=None):
        """The six thought vectors of a run on prompt p. If (t, zt) is given: thoughts 1..t-1 = ctx_thoughts[...],
        thought t = zt, thoughts t+1..6 recomputed."""
        s, lat, e = self.positions(p)
        dev = self.base_causallm.device
        emb = self.embedding(torch.tensor([p], device=dev))
        if t is None:
            out = self.base_causallm(inputs_embeds=emb[:, : s + 1], use_cache=True, output_hidden_states=True)
            past, z, th = out.past_key_values, self.next_thought(out.hidden_states[-1][:, -1]), []
            t0 = 1
        else:
            pre = emb.clone()
            for u in range(1, t):
                pre[0, lat[u - 1]] = ctx_thoughts[u - 1].to(pre)
            out = self.base_causallm(inputs_embeds=pre[:, : lat[t - 1]], use_cache=True)
            past, z = out.past_key_values, zt.to(emb).view(1, -1)
            th = [ctx_thoughts[u - 1].to(emb) for u in range(1, t)]
            t0 = t
        for u in range(t0, K + 1):
            th.append(z.view(-1))
            if u == K:
                break
            out = self.base_causallm(inputs_embeds=z.view(1, 1, -1), past_key_values=past,
                                     position_ids=torch.tensor([[lat[u - 1]]], device=dev), use_cache=True, output_hidden_states=True)
            past, z = out.past_key_values, self.next_thought(out.hidden_states[-1][:, -1])
        return torch.stack(th)

    # ---------------- readout ----------------
    @torch.no_grad()
    def readout_generate(self, p, emb, cache, knockout=None):
        from common.latent_readout import _mask, legacy
        dev = emb.device
        e = len(p) - 1
        past = tuple((k, v) for k, v in cache)
        x, pos, gen = emb[:, e:e + 1], e, []
        max_new = 64 if self.family == "coconut" else 256
        for i in range(max_new):
            out = self.base_causallm(inputs_embeds=x, past_key_values=past, attention_mask=_mask(e, 1 + i, knockout, dev),
                                     position_ids=torch.tensor([[pos]], device=dev), use_cache=True)
            logits = out.logits[0, -1]
            if self.family == "codi":
                logits = logits[: self.vocab_cap]
            nxt = int(torch.argmax(logits))
            if self.family == "coconut":  # Coconut.generate: first token always kept; later ones stop at eos/eot
                if i > 0 and nxt in self.eos_ids:
                    break
            elif nxt in self.eos_ids:
                break
            gen.append(nxt)
            past = tuple(legacy(out.past_key_values))
            x = self.embedding(torch.tensor([[nxt]], device=dev))
            pos += 1
        text = self.tok.decode([g for g in gen if g < len(self.tok)], skip_special_tokens=True)
        if self.family == "coconut":
            return text.split("#")[-1].replace(",", "").strip()
        if "The answer is:" not in text:
            return None
        return text.split("The answer is:")[-1].strip().replace(",", "")


def _codi_state(sd, prefix):
    """Merge LoRA into the base weights (GPT-2 Conv1D: [in, out] weights)."""
    scaling, new, used = 32 / 128, {}, set()
    for k, v in sd.items():
        if not k.startswith(prefix) or "lora_" in k:
            continue
        kk = k[len(prefix):].replace(".base_layer", "")
        new[kk] = v.float()
        used.add(k)
        if k.endswith(".base_layer.weight"):
            ka, kb = k.replace("base_layer.weight", "lora_A.default.weight"), k.replace("base_layer.weight", "lora_B.default.weight")
            delta = sd[kb].float() @ sd[ka].float()  # [out, in]
            new[kk] = new[kk] + scaling * delta.T
            used |= {ka, kb}
    return new, used


def load(kind, device="cuda"):
    """kind: gpt2_coconut[:<checkpoint file>] | llama_coconut[:<checkpoint file>] | codi_gpt2[:<checkpoint file>]"""
    name, _, path = kind.partition(":")
    if name == "gpt2_coconut":
        from common.model_utils import GSM_CKPT, load_coconut
        model, tok, ids = load_coconut(path or GSM_CKPT)
        return LatentModel(name, model.base_causallm, tok, model.embedding, {ids["eos"]},
                           {"start_id": ids["start"], "end_id": ids["end"], "latent_id": ids["latent"], "coconut": model})
    if name == "llama_coconut":
        from coconut import Coconut
        base_dir = os.path.join(CK, "llama32-1b-base")
        tok = AutoTokenizer.from_pretrained(base_dir)
        tok.pad_token = tok.eos_token
        for t in ["<|start-latent|>", "<|end-latent|>", "<|latent|>"]:
            tok.add_tokens(t)
        base = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(base_dir), attn_implementation="eager", torch_dtype=torch.float32)
        base.resize_token_embeddings(len(tok))
        ids = {n: tok.convert_tokens_to_ids(t) for n, t in [("start", "<|start-latent|>"), ("end", "<|end-latent|>"), ("latent", "<|latent|>")]}
        model = Coconut(base, ids["latent"], ids["start"], ids["end"], tok.eos_token_id)
        sd = torch.load(path or os.path.join(CK, "llama32-1b-gsm8k-coconut", "checkpoint_10"), map_location="cpu", weights_only=True)
        res = model.load_state_dict(sd, strict=False)
        bad = [k for k in res.missing_keys + res.unexpected_keys if "rotary_emb" not in k]
        assert not bad, f"Llama Coconut checkpoint mismatch: {bad[:10]}"
        model.to(device).eval()
        return LatentModel(name, model.base_causallm, tok, model.embedding, {tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>")},
                           {"start_id": ids["start"], "end_id": ids["end"], "latent_id": ids["latent"], "coconut": model})
    if name == "codi_gpt2":
        path = path or os.path.join(CK, "codi-gpt2", "pytorch_model.bin")
        if path.endswith(".safetensors"):
            from safetensors.torch import load_file
            sd = load_file(path)
        else:
            sd = torch.load(path, map_location="cpu", weights_only=True)
        sd = {k: v for k, v in sd.items() if not k.startswith("decoder.")}  # SIM-CoT's auxiliary decoder (training only)
        tok = AutoTokenizer.from_pretrained(MODEL_ID)
        base = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
        eos = {tok.eos_token_id}
        V = base.config.vocab_size
        base.resize_token_embeddings(V + 3)
        new, used = _codi_state(sd, "codi.base_model.model.")
        res = base.load_state_dict({k: v.to(torch.bfloat16) for k, v in new.items()}, strict=False)
        bad = [k for k in res.missing_keys + res.unexpected_keys if not k.endswith((".attn.bias", ".attn.masked_bias")) and "rotary_emb" not in k
               and not (k == "lm_head.weight" and base.config.tie_word_embeddings)]
        assert not bad, f"CODI checkpoint mismatch: {bad[:10]}"
        H = base.config.hidden_size
        prj = nn.Sequential(nn.Dropout(0.0), nn.Linear(H, H), nn.GELU(), nn.Linear(H, H))
        prj.add_module("ln", nn.LayerNorm(H))
        prj.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("prj.")})
        used |= {k for k in sd if k.startswith("prj.")}
        assert used == set(sd), f"unused checkpoint keys: {sorted(set(sd) - used)[:10]}"
        base.to(device).eval()
        prj = prj.to(device=device, dtype=torch.bfloat16).eval()
        return LatentModel(name, base, tok, base.get_input_embeddings(), eos,
                           {"bot_id": V + 1, "eot_id": V + 2, "pad_id": V, "prj": prj, "vocab_cap": base.config.vocab_size - 1})
    raise ValueError(kind)
