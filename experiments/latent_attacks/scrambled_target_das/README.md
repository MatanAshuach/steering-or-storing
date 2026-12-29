# Scrambled-target DAS subspaces

Retrains DAS with a fraction p in {0, 1/4, 1/2, 3/4, 1} of scrambled training targets (two training series) and tracks interchange accuracy, the raw energy share and the excess over each subspace's own matched controls. Stage A: GPT-2 Coconut (`run_scrambled_target_das.py`; the endpoints are `das_seeds_and_scrambled` subspaces). Stage B: CODI-GPT-2 and Llama-3.2-1B Coconut (`run_scrambled_target_das_codi_llama.py`).

- **Models:** GPT-2 Coconut, CODI-GPT-2, Llama-3.2-1B Coconut.
- **Paper:** Sec. 5, App. D.2 (Figures 7 and 9).
- **Status:** Registered 2026-10-28, before any of its quantities were computed. Hypotheses, estimates and tests: `results/scrambled_target_das/RESULTS.md`, `results/scrambled_target_das_codi_llama/RESULTS.md`.
- **Run:** `bash run.sh` (GPU). Records: `results/scrambled_target_das`, `results/scrambled_target_das_codi_llama`.
