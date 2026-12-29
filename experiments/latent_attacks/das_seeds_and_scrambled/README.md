# Extra seeds and fully scrambled targets (GPT-2 Coconut)

Retrains the GPT-2 Coconut DAS subspace with two further seeds and with fully scrambled targets (each pair's target replaced by another pair's answer, a derangement), and measures the attacks' excess over each subspace's own matched controls.

- **Models:** GPT-2 Coconut.
- **Paper:** Sec. 3, App. D.2.
- **Status:** Registered 2026-10-28, before any of its quantities were computed. Hypotheses, estimates and tests: `results/das_seeds_and_scrambled/RESULTS.md`.
- **Run:** `bash run.sh` (GPU). Records: `results/das_seeds_and_scrambled`.
