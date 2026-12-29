# C40 — extra-seed and scrambled-value DAS controls (results)

Pre-registered. E1 units: 198. Validity gates passed: **True**.

```
{
 "orth_err_max": 3.5762786865234375e-07,
 "G_orthonormal": true,
 "scram_fixed_points": 0,
 "scram_same_answer": 0,
 "scram_is_permutation": true,
 "scram2_fixed_points": 0,
 "scram2_same_answer": 0,
 "scram2_is_permutation": true,
 "G_scramble": true,
 "G_dev_disjoint": true,
 "G_c1_reproduces": true,
 "passed": true
}
```

## Confirmatory (Holm over the four)

| hypothesis | n (test/valid) | mean diff [95% CI] | mean test / valid | p (pooled) | p (Holm) | verdict |
|---|---|---|---|---|---|---|
| C40-H1 seed23: f(seed23) > f(GM of seed23) | 38 (23/15) | +0.271 [+0.228, +0.314] | +0.297 / +0.233 | 3.6e-12 | 7.3e-12 | **STRONG** |
| C40-H1 seed24: f(seed24) > f(GM of seed24) | 39 (23/16) | +0.277 [+0.233, +0.317] | +0.299 / +0.245 | 5.5e-12 | 7.3e-12 | **STRONG** |
| C40-H2 a: f(seed23) > f(scram) | 198 (132/66) | +0.133 [+0.121, +0.145] | +0.136 / +0.128 | 6.5e-32 | 2.6e-31 | **STRONG** |
| C40-H2 b: f(orig) > f(scram) | 198 (132/66) | +0.135 [+0.122, +0.148] | +0.137 / +0.13 | 4.7e-31 | 1.4e-30 | **STRONG** |

## Descriptive

| subspace | dev IIA | mean f(E1) [CI] | mean f(E2) | overlap with orig | excess over own GM [CI] (n) |
|---|---|---|---|---|---|
| orig | 0.82 (Exp 22) | 0.385 [0.369, 0.4] | 0.386 | 1 | 0.279 [0.235, 0.321] (39) |
| seed23 | 0.822 | 0.383 [0.368, 0.398] | 0.385 | 0.741 | 0.271 [0.228, 0.314] (38) |
| seed24 | 0.813 | 0.387 [0.372, 0.402] | 0.389 | 0.771 | 0.277 [0.233, 0.32] (39) |
| scram | 0.307 | 0.25 [0.24, 0.26] | 0.251 | 0.374 | 0.165 [0.139, 0.192] (40) |
| scram2 | 0.178 | 0.241 [0.231, 0.252] | 0.237 | 0.379 | 0.138 [0.109, 0.171] (40) |

Paired against scram2 (descriptive): f(seed23) - f(scram2) 0.142 [0.129, 0.154]; f(orig) - f(scram2) 0.143 [0.13, 0.157]

Seeds minus original (descriptive): seed23 -0.00164 [-0.00637, 0.00305]; seed24 0.00227 [-0.0019, 0.00681]

Gain-matched units attempted: 40; included per subspace: {'orig': 39, 'seed23': 38, 'seed24': 39, 'scram': 40, 'scram2': 40}.

Reading note (pre-stated): the scrambled subspaces reached dev IIA 0.31 / 0.18 on the true value and share ≈ 0.38 of the original code, so they are not value-free. H2 is therefore a conservative contrast: a pass is informative; a failure is ambiguous rather than a refutation.

