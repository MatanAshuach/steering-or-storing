# Sensitivity-matched controls

Builds 16-dimensional control subspaces orthogonal to the DAS subspace whose local readout-gain spectrum matches it (construction and acceptance rules: App. B), measures the attacks' energy share in each, and searches restricted to the matched controls. The pilot (40 GPT-2 Coconut questions, `run_matched_controls_pilot.py`) fixed the matching rules; the main run (`run_matched_controls.py`) applies them unchanged to other questions in the three models.

- **Models:** GPT-2 Coconut, CODI-GPT-2, Llama-3.2-1B Coconut.
- **Paper:** Sec. 3-4, App. B.
- **Status:** Registered 2026-10-27 (pilot), 2026-10-28 (main run), before any of its quantities were computed. Hypotheses, estimates and tests: `results/matched_controls_pilot/RESULTS.md`, `results/matched_controls_main/RESULTS.md`.
- **Run:** `bash run.sh` (GPU). Records: `results/matched_controls_pilot`, `results/matched_controls_main`.
