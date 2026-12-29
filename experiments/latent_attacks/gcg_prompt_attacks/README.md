# GCG prompt-level attacks

GCG searches for short token spans that, inserted before the final sentence of a question, make GPT-2 Coconut give the answer of an edited question. The attacked questions are fixed in `results/units/`: 150 test and 80 validation questions that both GPT-2 Coconut and a GPT-2 chain-of-thought model answer correctly before and after the edit. The stored spans are re-encoded by `prompt_attacks_in_das`, which holds the tests.

- **Models:** GPT-2 Coconut.
- **Paper:** App. D.6.
- **Status:** Provides the spans; no hypothesis is tested here. Outcomes: `results/RESULTS.md`.
- **Run:** `bash run.sh` (GPU). Records: results/ (in this folder).
