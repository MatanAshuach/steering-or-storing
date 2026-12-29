# Principal axes and value-change axes

Two subspaces at the DAS thought without an interchange objective, built from the DAS training pairs: the top 16 principal directions of the clean thought, and the top 16 eigenvectors of the thought changes caused by first-step edits. Each is compared with the DAS subspace through its own matched controls. GPT-2 Coconut was rerun with 16 candidate draws per question (`results/variance_subspaces_gpt2_16_draws`).

- **Models:** GPT-2 Coconut, CODI-GPT-2, Llama-3.2-1B Coconut.
- **Paper:** Sec. 3, App. B.
- **Status:** Registered 2026-10-29, before any of its quantities were computed. Hypotheses, estimates and tests: `results/variance_subspaces/RESULTS.md`.
- **Run:** `bash run.sh` (GPU). Records: `results/variance_subspaces`, `results/variance_subspaces_gpt2_16_draws`.
