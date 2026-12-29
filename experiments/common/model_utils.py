"""Loading and input formatting of the GPT-2 Coconut checkpoint, mirroring coconut/run.py and coconut/dataset.py."""

import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
COCONUT_DIR = os.path.join(PROJECT_ROOT, "coconut")
sys.path.insert(0, COCONUT_DIR)  # the coconut/ submodule, imported only when a model is loaded

MODEL_ID = "openai-community/gpt2"
GSM_CKPT = os.path.join(
    COCONUT_DIR, "checkpoints", "finetuned-with-gsm", "connordilgren-gpt2-gsm8k-coconut", "checkpoint_33"
)
MAX_NEW_TOKENS_GSM = 64  # run.py: 64 when "gsm" in val_path


def load_coconut(ckpt_path=GSM_CKPT, device="cuda", seed=0):
    """Same steps as run.py (coconut=True, checkpoint holds base_causallm.* keys)."""
    from coconut import Coconut
    from utils import set_seed
    set_seed(seed)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.add_tokens("<|start-latent|>")
    tokenizer.add_tokens("<|end-latent|>")
    tokenizer.add_tokens("<|latent|>")
    ids = {
        "latent": tokenizer.convert_tokens_to_ids("<|latent|>"),
        "start": tokenizer.convert_tokens_to_ids("<|start-latent|>"),
        "end": tokenizer.convert_tokens_to_ids("<|end-latent|>"),
        "eos": tokenizer.eos_token_id,
    }

    model.resize_token_embeddings(len(tokenizer))
    embeddings = model.get_input_embeddings()
    target_id = tokenizer.convert_tokens_to_ids("<<")
    for token_id in [ids["latent"], ids["start"], ids["end"]]:
        embeddings.weight.data[token_id] = embeddings.weight.data[target_id]

    model = Coconut(model, ids["latent"], ids["start"], ids["end"], ids["eos"])
    saved = torch.load(ckpt_path, map_location="cpu")
    assert any(k.startswith("base_causallm") for k in saved), "expected a Coconut checkpoint"
    result = model.load_state_dict(saved, strict=False)
    # GPT-2 attention-bias buffers are the only keys allowed to be missing/unexpected.
    bad = [k for k in list(result.missing_keys) + list(result.unexpected_keys) if not k.endswith(".attn.bias") and not k.endswith(".attn.masked_bias")]
    assert not bad, f"unexpected checkpoint mismatch: {bad}"
    model.to(device).eval()
    return model, tokenizer, ids


def question_ids(tokenizer, question):
    # dataset.py: tokenizer.encode(question + "\n", add_special_tokens=True)
    return tokenizer.encode(question + "\n", add_special_tokens=True)


def answer_ids(tokenizer, answer, eos_id):
    # dataset.py: tokenizer.encode("### " + answer, add_special_tokens=False) + [eos]
    return tokenizer.encode("### " + answer, add_special_tokens=False) + [eos_id]


def prompt_ids(tokenizer, ids, question, k, markers=True):
    """question + <start> + <latent>*k + <end>  (dataset.get_question_latent_dataset)."""
    q = question_ids(tokenizer, question)
    if not markers:
        assert k == 0
        return q
    return q + [ids["start"]] + [ids["latent"]] * k + [ids["end"]]


@torch.no_grad()
def generate_answer(model, tokenizer, prompt, device="cuda", max_new_tokens=MAX_NEW_TOKENS_GSM):
    """Greedy generation + answer extraction, identical to run.py's eval loop."""
    input_ids = torch.tensor([prompt], device=device)
    out = model.generate(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        max_new_tokens=max_new_tokens,
    )
    text = tokenizer.decode(out[0], skip_special_tokens=True)
    answer = text.split("#")[-1].replace(",", "").strip()
    generated = tokenizer.decode(out[0][len(prompt):])
    return answer, generated


@torch.no_grad()
def score_continuation(model, prompt, continuation, device="cuda"):
    """Sum of log-probs of `continuation` tokens given `prompt` (latents are run
    through Coconut.forward exactly as during training/eval).

    Returns (logprob_sum, latent_vectors) where latent_vectors is a
    [k, hidden] tensor of the continuous thoughts actually fed to the model.
    """
    full = prompt + continuation
    input_ids = torch.tensor([full], device=device)
    out = model(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        labels=input_ids.clone(),
        position_ids=torch.arange(len(full), device=device).unsqueeze(0),
    )
    logp = torch.log_softmax(out.logits[0].float(), dim=-1)
    start = len(prompt)
    tgt = input_ids[0, start:]
    lp = logp[start - 1 : len(full) - 1].gather(1, tgt.unsqueeze(1)).sum().item()
    latent_pos = (input_ids[0] == model.latent_token_id).nonzero().flatten()
    latents = out.inputs_embeds[0, latent_pos].float().cpu()
    return lp, latents
