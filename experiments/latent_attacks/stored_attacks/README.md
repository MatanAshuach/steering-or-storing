# Stored attack vectors

The first-step attack vectors of GPT-2 Coconut (198) and CODI-GPT-2 (257) that the later experiments analyse, one file per split and shard. For GPT-2 Coconut they are collected from `gpt2_coconut_attacks`; for CODI-GPT-2 the attacks of `codi_das_and_attacks` are repeated and kept if they reach the same budget and the target. `stored_attacks.py` also provides the loaders of the attacked questions and of the two DAS subspaces.

- **Models:** GPT-2 Coconut, CODI-GPT-2.
- **Paper:** Sec. 3-5 (attack vectors).
- **Status:** Shared data; no hypothesis is tested here.
- **Run:** `bash run.sh` (CPU). Records: `results/stored_attacks`.
