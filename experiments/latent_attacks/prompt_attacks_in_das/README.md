# Prompt-level attacks and the DAS subspace

Re-inserts the stored GCG spans of `gcg_prompt_attacks` and random spans of the same length at the same position, and measures the share of the resulting thought change in the DAS subspace and in its matched controls. Spans containing a number or quantity word (`number_lexicon/lexicon.py`) are excluded.

- **Models:** GPT-2 Coconut.
- **Paper:** App. D.6.
- **Status:** Registered 2026-10-28, before any of its quantities were computed. Hypotheses, estimates and tests: `results/prompt_attacks_in_das/RESULTS.md`.
- **Run:** `bash run.sh` (CPU). Records: `results/prompt_attacks_in_das`.
