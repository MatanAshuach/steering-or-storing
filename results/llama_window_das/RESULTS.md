# C42 Stage A — Llama-1B Coconut window codes (results)

Pre-registered. Held-out questions: 235. Validity gates passed: **True**.

```
{
 "orth_err_max": 5.960464477539062e-07,
 "zero_reproduces_clean_min": 1.0,
 "random_controls_match": true,
 "dev_disjoint": "by construction (C27 load_pairs: dev questions are removed from train)",
 "passed": true
}
```

## Confirmatory (paired exact McNemar, Holm over the two)

| hypothesis | IIA a | IIA b | diff | a only / b only | p | p (Holm) | verdict |
|---|---|---|---|---|---|---|---|
| C42-H1: IIA(w12) > IIA(t1) | 0.379 | 0.243 | +0.136 | 41 / 9 | 2.8e-06 | 5.6e-06 | **STRONG** |
| C42-H2: IIA(w12) > IIA(t1_r32) | 0.379 | 0.306 | +0.072 | 29 / 12 | 0.0058 | 0.0058 | **STRONG** |

## All codes (descriptive)

| code | positions | rank per thought | trained | IIA | selected epoch | captured share of the natural displacement per thought |
|---|---|---|---|---|---|---|
| t1 | [1] | 16 | True | 0.243 | 4 | t1: 0.30 |
| t1_r32 | [1] | 32 | True | 0.306 | 4 | t1: 0.34 |
| w12 | [1, 2] | 16 | True | 0.379 | 2 | t1: 0.23, t2: 0.24 |
| w123 | [1, 2, 3] | 16 | True | 0.455 | 3 | t1: 0.21, t2: 0.22, t3: 0.19 |
| w12_rand | [1, 2] | 16 | False | 0.000 | None | t1: 0.01, t2: 0.01 |
| w123_rand | [1, 2, 3] | 16 | False | 0.000 | None | t1: 0.01, t2: 0.01, t3: 0.01 |

Window gain over both single-thought references (min over t1, t1_r32): w12 +0.072; w123 +0.149. Stage B criterion (≥ 0.10) met: **True**

Reading note: IIA is measured on the same held-out questions used for epoch selection (as registered); this favours every trained code equally and the untrained random windows not at all.

