# Attack-derived subspace from later-step attacks

Builds the attack-derived subspace from the stored attacks toward later-step targets (which leave the first intermediate value unchanged) and from an equal number of first-step attacks, and compares their interchange accuracy and transplant rates.

- **Models:** GPT-2 Coconut.
- **Paper:** Sec. 5, App. D.3.
- **Status:** Registered 2026-11-11, before any of its quantities were computed. Hypotheses, estimates and tests: `results/later_step_attack_subspace/RESULTS.md`.
- **Run:** `bash run.sh` (CPU). Records: `results/later_step_attack_subspace`.
