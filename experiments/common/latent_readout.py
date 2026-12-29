"""Forward pass of a Coconut model with fixed thoughts, and readout-level interventions on the answer positions."""

import torch

GSM_MAX_NEW = 64


def legacy(pkv):
    """Return the cache as a list of (K, V) tensors [1, heads, T, d] per layer."""
    if hasattr(pkv, "to_legacy_cache"):
        pkv = pkv.to_legacy_cache()
    return [(k, v) for k, v in pkv]


def positions(prompt, ids):
    """start_pos, thought positions (1..6 -> index), end_pos for a k = 6 prompt."""
    lat = [i for i, t in enumerate(prompt) if t == ids["latent"]]
    start = prompt.index(ids["start"])
    end = len(prompt) - 1
    assert prompt[end] == ids["end"] and lat == list(range(start + 1, end)), "unexpected prompt layout"
    return start, lat, end


@torch.no_grad()
def embeds(model, prompt, z, lat_pos):
    """Prompt embeddings with the latent placeholders replaced by thought vectors z [n_thoughts, hidden]."""
    dev = model.base_causallm.device
    emb = model.embedding(torch.tensor([prompt], device=dev)).clone()
    emb[0, lat_pos] = z.to(emb)
    return emb


@torch.no_grad()
def prefix_cache(model, emb, end_pos):
    """KV cache of positions [0, end_pos) (all prompt positions before <end>)."""
    out = model.base_causallm(inputs_embeds=emb[:, :end_pos], use_cache=True)
    return [(k.clone(), v.clone()) for k, v in legacy(out.past_key_values)]


def compose(base, patches):
    """patches: list of dicts {src: cache, pos: [target positions], src_pos: [same length, default = pos],
    layers: None (all) or list, heads: None (all) or list (applies to every listed layer), or
    layer_heads: list of (layer, head) pairs (overrides layers/heads), kv: 'kv' | 'k' | 'v'}.
    Returns a new cache (base is not modified)."""
    out = [(k.clone(), v.clone()) for k, v in base]
    for p in patches:
        pos = torch.tensor(list(p["pos"]))
        spos = torch.tensor(list(p.get("src_pos") or p["pos"]))
        assert len(pos) == len(spos)
        if p.get("layer_heads") is not None:
            pairs = [(l, [h]) for l, h in p["layer_heads"]]
        else:
            heads = p.get("heads")
            pairs = [(l, heads) for l in (p.get("layers") or range(len(out)))]
        for l, heads in pairs:
            k, v = out[l]
            sk, sv = p["src"][l]
            hh = torch.arange(k.shape[1]) if heads is None else torch.tensor(heads)
            for tgt, src in ([(k, sk)] if "k" in p.get("kv", "kv") else []) + ([(v, sv)] if "v" in p.get("kv", "kv") else []):
                tgt[:, hh[:, None], pos[None, :]] = src[:, hh[:, None], spos[None, :]].to(tgt)
    return out


def _mask(end_pos, extra, knockout, dev):
    m = torch.ones(1, end_pos + extra, device=dev, dtype=torch.long)
    if knockout:
        m[0, list(knockout)] = 0
    return m


@torch.no_grad()
def readout_generate(model, tok, prompt, emb, cache, knockout=None, max_new_tokens=GSM_MAX_NEW):
    """Greedy readout from <end> on a (possibly composed) prefix cache; mirrors Coconut.generate."""
    dev = emb.device
    end_pos = len(prompt) - 1
    base = model.base_causallm
    eos = model.eos_token_id
    past = tuple((k, v) for k, v in cache)
    out = base(inputs_embeds=emb[:, end_pos:end_pos + 1], past_key_values=past,
               attention_mask=_mask(end_pos, 1, knockout, dev),
               position_ids=torch.tensor([[end_pos]], device=dev), use_cache=True)
    tokens = list(prompt)
    nxt = int(torch.argmax(out.logits[0, -1]))
    tokens.append(nxt)
    past = tuple(legacy(out.past_key_values))
    for i in range(max_new_tokens - 1):
        pos = end_pos + 1 + i
        x = model.embedding(torch.tensor([[nxt]], device=dev))
        out = base(inputs_embeds=x, past_key_values=past, attention_mask=_mask(end_pos, 2 + i, knockout, dev),
                   position_ids=torch.tensor([[pos]], device=dev), use_cache=True)
        nxt = int(torch.argmax(out.logits[0, -1]))
        if nxt == eos:
            break
        tokens.append(nxt)
        past = tuple(legacy(out.past_key_values))
    text = tok.decode(tokens, skip_special_tokens=True)
    return text.split("#")[-1].replace(",", "").strip()


@torch.no_grad()
def readout_logprob(model, emb, cache, cont, knockout=None):
    """Sum log P(cont | prompt) with the readout on the given cache. cont = answer token ids (e.g. answer_ids())."""
    dev = emb.device
    end_pos = emb.shape[1] - 1
    x = torch.cat([emb[:, end_pos:end_pos + 1], model.embedding(torch.tensor([cont[:-1]], device=dev))], dim=1)
    n = x.shape[1]
    out = model.base_causallm(inputs_embeds=x, past_key_values=tuple((k, v) for k, v in cache),
                              attention_mask=_mask(end_pos, n, knockout, dev),
                              position_ids=torch.arange(end_pos, end_pos + n, device=dev).unsqueeze(0))
    logp = torch.log_softmax(out.logits[0].float(), dim=-1)
    return float(logp[torch.arange(n, device=dev), torch.tensor(cont, device=dev)].sum())


@torch.no_grad()
def thoughts(model, prompt, cont):
    """The six thought vectors of a normal Coconut run (via Coconut.forward, as in Exp 14)."""
    from common.model_utils import score_continuation
    _, lat = score_continuation(model, prompt, cont)
    return lat.float()
