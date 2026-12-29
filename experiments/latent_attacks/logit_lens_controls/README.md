# Controls matched in number-logit gain

Matched controls built with the same construction and tolerances, but on the gain of the number logits (logit lens at the last layer) instead of the final hidden states; also the gradient of the target's logit margin at zero edit.

- **Models:** GPT-2 Coconut, CODI-GPT-2, Llama-3.2-1B Coconut.
- **Paper:** Sec. 3, App. B.
- **Status:** Registered 2026-11-08, before any of its quantities were computed. Hypotheses, estimates and tests: `results/logit_lens_controls/RESULTS.md`.
- **Run:** `bash run.sh` (GPU). Records: `results/logit_lens_controls`.
