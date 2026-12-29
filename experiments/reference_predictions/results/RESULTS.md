# Experiment 3 — Latent necessity on GSM8K: results

Checkpoint `connordilgren-gpt2-gsm8k-coconut/checkpoint_33` (c_thought=2, 6 latents = first 3 steps). Greedy, max_new_tokens=64, answer extraction as in `run.py`. Only k changes between columns.

## Sanity check

- Original `run.py` (official coconut/run.py evaluation, stored in `reference_runpy/`): 33.1% on test. Our k6 predictions identical on **1319/1319** examples.

## Accuracy (%) per condition

| split | k0 | k1 | k2 | k3 | k4 | k5 | k6 | q_only |
|---|---|---|---|---|---|---|---|---|
| test (n=1319) | 8.1 | 8.3 | 15.2 | 19.0 | 23.4 | 27.2 | 33.1 | 5.8 |
| valid (n=500) | 7.6 | 8.2 | 13.4 | 19.0 | 24.6 | 28.6 | 36.6 | 7.2 |

## k6 vs k0 (number of examples)

| split | both correct (LI) | k6 only (**LD**) | k0 only (LH) | both wrong | McNemar exact p |
|---|---|---|---|---|---|
| test | 80 | 357 | 27 | 855 | 1.2e-74 |
| valid | 28 | 155 | 10 | 307 | 1.4e-34 |

## H4 — do fewer thoughts make the model write more steps in language?

Mean number of `<<…>>` calculations written after the thoughts:

| split | k0 | k1 | k2 | k3 | k4 | k5 | k6 | q_only |
|---|---|---|---|---|---|---|---|---|
| test | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| valid | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## H1-GSM and features — LD vs LI (Mann–Whitney, BH-FDR q<0.10 on test; one-sided confirmation on valid)

**Test** (LD n=357, LI n=80):

| feature | mean_LD | mean_LI | rank_biserial | p | q_BH |
|---|---|---|---|---|---|
| n_ops_add | 0.706 | 0.512 | 0.187 | 0.00392 | 0.0314 |
| question_tokens | 47 | 45.5 | 0.101 | 0.157 | 0.55 |
| n_gold_steps | 2.59 | 2.52 | 0.0808 | 0.225 | 0.55 |
| n_numbers_question | 2.84 | 2.66 | 0.0754 | 0.275 | 0.55 |
| n_ops_mul | 1.12 | 1.2 | -0.0401 | 0.556 | 0.713 |
| log10_max_abs_value | 1.98 | 1.87 | 0.039 | 0.586 | 0.713 |
| n_ops_div | 0.513 | 0.537 | -0.0273 | 0.664 | 0.713 |
| n_ops_sub | 0.499 | 0.487 | 0.0229 | 0.713 | 0.713 |

**Confirmation on valid** (LD n=155):

| feature | mean_LD | mean_LI | rank_biserial | p | replicated |
|---|---|---|---|---|---|
| n_ops_add | 0.735 | 0.286 | 0.287 | 0.00364 | True |

- Logistic regression LD ~ n_gold_steps among k6-correct, **test**: slope 0.087 ± 0.140 (log-odds per step), p = 0.54, n = 437.
- Logistic regression LD ~ n_gold_steps among k6-correct, **valid**: slope 0.428 ± 0.249 (log-odds per step), p = 0.085, n = 183.

## LD rate and accuracy by number of gold steps (test+valid pooled)

| gold steps | n | acc k0 | acc k6 | LD (% of all) | LH (% of all) |
|---|---|---|---|---|---|
| 1 | 115 | 13.0 | 37.4 | 27.8 | 3.5 |
| 2 | 512 | 12.1 | 56.4 | 45.3 | 1.0 |
| 3 | 504 | 7.5 | 39.5 | 34.7 | 2.8 |
| 4 | 381 | 4.5 | 17.3 | 14.2 | 1.3 |
| 5 | 191 | 4.7 | 9.9 | 8.4 | 3.1 |
| 6 | 75 | 4.0 | 4.0 | 2.7 | 2.7 |
| 7 | 29 | 0.0 | 3.4 | 3.4 | 0.0 |
| 8 | 12 | 8.3 | 0.0 | 0.0 | 8.3 |

`k_min` (stable-match point) distribution among k6-correct (pooled): {0.0: 52, 1.0: 38, 2.0: 112, 3.0: 73, 4.0: 91, 5.0: 106, 6.0: 148}; Spearman(k_min, n_gold_steps) = 0.437 (p = 2.4e-30).
