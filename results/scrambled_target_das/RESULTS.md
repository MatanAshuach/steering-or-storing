# C44 — fidelity by design: partially scrambled DAS codes (results)

Pre-registered. Units: 198 E1 (40 with gain-matched cells). Validity gates passed: **True**.

```
{
 "orth_err_max": 4.76837158203125e-07,
 "c21_g3": true,
 "a25_n_scrambled": 545,
 "a25_size_ok": true,
 "a25_matches_c40_derangement": true,
 "a25_no_same_answer": true,
 "a25_nested": true,
 "a50_n_scrambled": 1089,
 "a50_size_ok": true,
 "a50_matches_c40_derangement": true,
 "a50_no_same_answer": true,
 "a50_nested": true,
 "a75_n_scrambled": 1634,
 "a75_size_ok": true,
 "a75_matches_c40_derangement": true,
 "a75_no_same_answer": true,
 "a75_nested": true,
 "b25_n_scrambled": 545,
 "b25_size_ok": true,
 "b25_matches_c40_derangement": true,
 "b25_no_same_answer": true,
 "b25_nested": true,
 "b50_n_scrambled": 1089,
 "b50_size_ok": true,
 "b50_matches_c40_derangement": true,
 "b50_no_same_answer": true,
 "b50_nested": true,
 "b75_n_scrambled": 1634,
 "b75_size_ok": true,
 "b75_matches_c40_derangement": true,
 "b75_no_same_answer": true,
 "b75_nested": true,
 "passed": true
}
```

## Confirmatory (per-unit slope on measured IIA, question-level, Holm over the two)

| hypothesis | n (test/valid) | mean diff [95% CI] | mean test / valid | p (pooled) | p (Holm) | verdict |
|---|---|---|---|---|---|---|
| C44-H1: slope of excess-over-own-GM on IIA > 0 | 40 (24/16) | +0.205 [+0.159, +0.254] | +0.223 / +0.179 | 1.2e-10 | 1.2e-10 | **STRONG** |
| C44-H2: slope of raw energy share on IIA > 0 | 198 (132/66) | +0.228 [+0.207, +0.248] | +0.233 / +0.218 | 4.8e-31 | 9.6e-31 | **STRONG** |

## Per subspace (descriptive)

| series | p | subspace | dev IIA | mean energy share f | mean excess over own GM (n) | overlap with original |
|---|---|---|---|---|---|---|
| A | 0.0 | seed23 | 0.822 | 0.383 | 0.271 (38) | 0.741 |
| A | 0.25 | a25 | 0.701 | 0.335 | 0.227 (40) | 0.642 |
| A | 0.5 | a50 | 0.622 | 0.307 | 0.195 (40) | 0.546 |
| A | 0.75 | a75 | 0.386 | 0.276 | 0.182 (40) | 0.445 |
| A | 1.0 | scram | 0.307 | 0.25 | 0.165 (40) | 0.374 |
| B | 0.0 | seed24 | 0.813 | 0.387 | 0.277 (39) | 0.771 |
| B | 0.25 | b25 | 0.701 | 0.339 | 0.238 (39) | 0.643 |
| B | 0.5 | b50 | 0.531 | 0.297 | 0.19 (40) | 0.531 |
| B | 0.75 | b75 | 0.398 | 0.265 | 0.154 (40) | 0.456 |
| B | 1.0 | scram2 | 0.178 | 0.241 | 0.138 (40) | 0.379 |

Manipulation check (Spearman of IIA on p): series A -1; series B -1.
Pooled fit over the 10 subspaces, mean excess = 0.0911 + 0.206 × IIA (descriptive; the intercept is the excess a learned output-influential subspace attracts without the value).

Endpoints (p = 0, 1) are C40's subspaces; their selected epochs differ (3, 4, 4, 4); new subspaces keep the last epoch.

