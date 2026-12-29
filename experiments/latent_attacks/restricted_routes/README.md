# Restricted routes

Repeats the minimal-budget search restricted to one subspace (route): the DAS subspace, the 16 directions of highest local readout gain (max-gain), the complement of the DAS subspace and a random 16-dimensional subspace, plus the unrestricted search. Needs the readout-Jacobian bases written by `readout_jacobian` (run by `run.sh`).

- **Models:** GPT-2 Coconut, CODI-GPT-2.
- **Paper:** Sec. 4, App. D.1.
- **Status:** Registered 2026-10-27, before any of its quantities were computed. Hypotheses, estimates and tests: `results/restricted_routes/RESULTS.md`.
- **Run:** `bash run.sh` (CPU). Records: `results/restricted_routes`, `results/readout_jacobian`.
