# Accuracy against the number of thoughts

GPT-2 Coconut on GSM8K with k = 0, ..., 6 continuous thoughts. Provides the reference predictions and thoughts that the input-edit step checks against; `reference_runpy/` holds the predictions of the official `coconut/run.py` evaluation, which the k = 6 condition reproduces example by example.

- **Models:** GPT-2 Coconut.
- **Paper:** Setup (clean accuracy).
- **Status:** Descriptive. Results: `results/RESULTS.md`.
- **Run:** `bash run.sh` (GPU). Records: results/ (in this folder).
