"""Coconut wrapper that can overwrite single thoughts; reference for the interventions of gpt2_coconut_das."""

import torch
from torch.nn import CrossEntropyLoss

from common.model_utils import COCONUT_DIR  # noqa: F401  (puts the coconut/ submodule on sys.path)
from coconut import Coconut, Outputs


class PatchCoconut(Coconut):
    """Original Coconut.forward (same math), plus: after thought t is filled, optionally overwrite it."""

    patch = None  # dict {thought_index (1-based): tensor[hidden]}

    def forward(self, input_ids, attention_mask, labels, position_ids, **kwargs):
        logits = []
        li = (input_ids == self.latent_token_id).nonzero().cpu().tolist()
        latent_lists = [[t for b, t in li if b == i] for i in range(input_ids.shape[0])]
        max_n_latents = max(len(l) for l in latent_lists)
        next_compute_range = (0, input_ids.shape[1])
        inputs_embeds = self.embedding(input_ids)
        if max_n_latents > 0:
            next_compute_range = (0, min(t for _, t in li))
        kv_cache = None
        for pass_idx in range(max_n_latents):
            if kv_cache is None:
                outputs = self.base_causallm(
                    inputs_embeds=inputs_embeds[:, next_compute_range[0]:next_compute_range[1], :],
                    attention_mask=attention_mask[:, next_compute_range[0]:next_compute_range[1]],
                    position_ids=position_ids[:, next_compute_range[0]:next_compute_range[1]],
                    output_hidden_states=True)
                offset = 0
            else:
                pkv = [(k[:, :, :next_compute_range[0], :], v[:, :, :next_compute_range[0], :]) for k, v in kv_cache]
                outputs = self.base_causallm(
                    inputs_embeds=inputs_embeds[:, next_compute_range[0]:next_compute_range[1], :],
                    attention_mask=attention_mask[:, :next_compute_range[1]],
                    position_ids=position_ids[:, next_compute_range[0]:next_compute_range[1]],
                    past_key_values=pkv, output_hidden_states=True)
                offset = next_compute_range[0]
            logits.append(outputs.logits)
            next_compute_range = (next_compute_range[1],
                                  input_ids.shape[1] if pass_idx + 1 >= max_n_latents else next_compute_range[1] + 1)
            hidden_states = outputs.hidden_states[-1]
            kv_cache = outputs.past_key_values
            fill = [(b, l[pass_idx]) for b, l in enumerate(latent_lists) if len(l) > pass_idx]
            b_idx = torch.tensor([b for b, _ in fill], device=inputs_embeds.device)
            t_idx = torch.tensor([t for _, t in fill], device=inputs_embeds.device)
            values = hidden_states[b_idx, t_idx - 1 - offset, :]
            if self.patch is not None and (pass_idx + 1) in self.patch:  # thought (pass_idx+1) is being filled
                values = self.patch[pass_idx + 1].to(values).unsqueeze(0).expand_as(values)
            inputs_embeds = inputs_embeds.index_put((b_idx, t_idx), values)
        outputs = self.base_causallm(
            inputs_embeds=inputs_embeds[:, next_compute_range[0]:next_compute_range[1], :],
            attention_mask=attention_mask[:, :next_compute_range[1]],
            position_ids=position_ids[:, next_compute_range[0]:next_compute_range[1]],
            past_key_values=([(k[:, :, :next_compute_range[0], :], v[:, :, :next_compute_range[0], :]) for k, v in kv_cache]
                             if kv_cache else None),
            output_hidden_states=True)
        logits.append(outputs.logits)
        self.gen_forward_cnt += max_n_latents + 1
        logits = torch.cat(logits, dim=-2)
        loss = CrossEntropyLoss()(logits[..., :-1, :].reshape(-1, logits.size(-1)), labels[..., 1:].reshape(-1))
        return Outputs(loss=loss, inputs_embeds=inputs_embeds, logits=logits)
