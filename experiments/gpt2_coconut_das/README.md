# DAS subspace of GPT-2 Coconut

Distributed alignment search on GPT-2 Coconut thoughts, trained on first-step edit pairs of GSM8K-Aug training questions. `das_t2_r16` (thought 2, rank 16) is the paper's DAS subspace; the other configurations give the comparisons over positions (thoughts 1-3) and ranks (1-64) in App. A. Evaluation on the test and validation edits gives the held-out interchange accuracy in Table 1.

- **Models:** GPT-2 Coconut.
- **Paper:** Setup, App. A (Table 1, position and rank).
- **Status:** Registered 2026-10-20, before any of its quantities were computed. Hypotheses, estimates and tests: `results/RESULTS.md`.
- **Run:** `bash run.sh` (GPU). Records: data/ and results/ (in this folder; results/models/das_t2_r16.pt).
