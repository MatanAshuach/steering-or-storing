# Experiment 37: thought swap (results)

Pre-registered. Swap = all latent thoughts replaced by those of a random other question (one seeded derangement). IR = answer changed.

## GSM8K

| model | split | S0 (ref) | acc before → after | IR | McNemar n10/n01 | H373 p | mean Δ log P(gold) | mean Δ log P(donor's answer) |
|---|---|---|---|---|---|---|---|---|
| gsm_gpt2_coconut | test | 33.1 (33.1) | 33.1 → 3.3 | 92.4% | 405/11 | 8.6e-105 | -4.73 | +7.74 |
| gsm_gpt2_coconut | valid | 36.6 (33.1) | 36.6 → 2.8 | 93.4% | 174/5 | 1.9e-45 | -4.57 | +7.29 |
| gsm_llama_coconut | test | 35.8 (35.8) | 35.8 → 25.2 | 52.9% | 181/41 | 1.8e-22 | -0.82 | +1.55 |
| gsm_llama_coconut | valid | 32.0 (35.8) | 32.0 → 22.6 | 53.4% | 61/14 | 1.9e-08 | -0.80 | +1.66 |
| gsm_codi_gpt2 | test | 41.8 (41.8) | 41.8 → 4.5 | 91.7% | 511/20 | 1.3e-124 | -4.17 | +5.20 |
| gsm_codi_gpt2 | valid | 40.8 (41.8) | 40.8 → 5.6 | 92.2% | 185/9 | 3.7e-44 | -3.46 | +5.25 |
| gsm_simcot_gpt2 | test | 39.5 (39.5) | 39.5 → 3.9 | 92.5% | 491/21 | 7.9e-118 | -4.25 | +4.78 |
| gsm_simcot_gpt2 | valid | 40.2 (39.5) | 40.2 → 5.2 | 91.4% | 182/7 | 2e-45 | -3.70 | +4.65 |

## Verdicts (discovery AND confirmation split)

- gsm_gpt2_coconut: H373 (swap not harmless on GSM8K) **SUPPORTED**
- gsm_llama_coconut: H373 (swap not harmless on GSM8K) **SUPPORTED**
- gsm_codi_gpt2: H373 (swap not harmless on GSM8K) **SUPPORTED**
- gsm_simcot_gpt2: H373 (swap not harmless on GSM8K) **SUPPORTED**
