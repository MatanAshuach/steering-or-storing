# C51 — DAS route vs matched-control route at 20/60/120 PGD steps (results)

Registered.

**Pre-registered reading: GAP PERSISTS**

## Gates

- C21: {"questions": 67, "rebuilt": 67, "G1": 1.0, "G2_gm16": 1.0, "G2_das": 1.0, "n_das_c32": 67, "pass": true}
- A2: {"questions": 60, "rebuilt": 60, "G1": 1.0, "G2_gm16": 1.0, "G2_das": 1.0, "n_das_c32": 60, "pass": true}

## C51-H1

| hypothesis | n (test/valid) | mean diff [95% CI] | mean test / valid | p (pooled) | p (Holm) | verdict |
|---|---|---|---|---|---|---|
| C51-H1 C21 (GPT-2 Coconut × GSM8K, t2): log eps(matched) - log eps(DAS) > 0 at k = 120 | 67 (46/21) | +1.16 [+1.04, +1.29] | +1.24 / +0.978 | 2.4e-12 | 4.7e-12 | **STRONG** |
| C51-H1 A2 (CODI-GPT-2 × GSM8K, t5): log eps(matched) - log eps(DAS) > 0 at k = 120 | 60 (44/16) | +1.54 [+1.39, +1.66] | +1.51 / +1.6 | 8.8e-12 | 8.8e-12 | **STRONG** |

## Retention and descriptive

### C21: GPT-2 Coconut × GSM8K, t2

- R = gap(k120) / gap(k20) = 1.010 [0.975, 1.045]; mean log gap {"20": 1.147, "60": 1.158, "120": 1.158}
- questions improved from k20 to k120: {"das": 7, "gm16": 6}

| k | success ≤ 0.4 (DAS / matched) | success in grid (DAS / matched) | median ε̂ (DAS / matched) | matched cheaper / dearer (sign p) |
|---|---|---|---|---|
| 20 | 0.93 / 0.19 | 1.00 / 0.75 | 0.28 / 0.80 | 0 / 63 (2.2e-19) |
| 60 | 0.96 / 0.19 | 1.00 / 0.79 | 0.28 / 0.80 | 0 / 63 (2.2e-19) |
| 120 | 0.99 / 0.19 | 1.00 / 0.79 | 0.28 / 0.80 | 0 / 63 (2.2e-19) |

### A2: CODI-GPT-2 × GSM8K, t5

- R = gap(k120) / gap(k20) = 1.000 [0.957, 1.046]; mean log gap {"20": 1.537, "60": 1.572, "120": 1.537}
- questions improved from k20 to k120: {"das": 3, "gm16": 2}

| k | success ≤ 0.4 (DAS / matched) | success in grid (DAS / matched) | median ε̂ (DAS / matched) | matched cheaper / dearer (sign p) |
|---|---|---|---|---|
| 20 | 0.78 / 0.05 | 0.95 / 0.12 | 0.40 / 2.26 | 0 / 57 (1.4e-17) |
| 60 | 0.82 / 0.05 | 0.97 / 0.12 | 0.40 / 2.26 | 0 / 58 (6.9e-18) |
| 120 | 0.82 / 0.05 | 0.97 / 0.15 | 0.40 / 2.26 | 0 / 58 (6.9e-18) |

