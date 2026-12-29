# Single-number input edits

For each GSM8K test and validation question, a first-step edit (E1: a number that is an operand of the first gold step only; the first intermediate value and the answer change) and a later-step edit (E2: an operand of the second step only; the first intermediate value is unchanged). The edited value keeps the token count and never occurs elsewhere in the question. GPT-2 Coconut is run on each question and its edits; units answered correctly in both versions are used by all later experiments.

- **Models:** GPT-2 Coconut.
- **Paper:** Setup, App. A.
- **Status:** Registered 2026-10-20, before any of its quantities were computed. Hypotheses, estimates and tests: `results/RESULTS.md`.
- **Run:** `bash run.sh` (GPU). Records: data/ and results/ (in this folder).
