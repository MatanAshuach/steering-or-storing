# C26 — Value swap inside the attack vector (results)

Pre-registered.

Gates: {'G1_full_reproduces_V1 C21': 1.0, 'G2_construction_max_err C21': 9.596571698929977e-16, 'G3_V2_distinct C21': 1.0, 'G1_full_reproduces_V1 A2': 1.0, 'G2_construction_max_err A2': 8.828596413322555e-16, 'G3_V2_distinct A2': 1.0}

Gates passed: {'G1_full_reproduces_V1 C21': True, 'G2_construction_max_err C21': True, 'G3_V2_distinct C21': True, 'G1_full_reproduces_V1 A2': True, 'G2_construction_max_err A2': True, 'G3_V2_distinct A2': True}

## Confirmatory hypotheses

| hypothesis | n (test/valid) | mean diff [95% CI] | mean test / valid | p (pooled) | p (Holm) | verdict |
|---|---|---|---|---|---|---|
| C26-H1 C21 (GPT-2 Coconut × GSM8K, t2): swap_V2 yields V2's answer more than swap_rand (0.13 vs 0.00; discordant [20, 0]) | 156 (106/50) | +0.128 [+0.0833, +0.18] | +0.132 / +0.12 | 9.5e-07 | 5.7e-06 | **STRONG** |
| C26-H2 C21 (GPT-2 Coconut × GSM8K, t2): swap_V2 yields V2's answer more than codeV2_only (0.13 vs 0.01; discordant [19, 1]) | 156 (106/50) | +0.115 [+0.0641, +0.167] | +0.123 / +0.1 | 2.0e-05 | 0.0001 | **STRONG** |
| C26-H3 C21 (GPT-2 Coconut × GSM8K, t2): under swap_V2 the answer is V2's more often than V1's (0.13 vs 0.10; discordant [20, 16]) | 156 (106/50) | +0.0256 [-0.0449, +0.103] | +0.0189 / +0.04 | 0.31 | 0.93 | **NOT SUPPORTED** |
| C26-H1 A2 (CODI-GPT-2 × GSM8K, t5): swap_V2 yields V2's answer more than swap_rand (0.02 vs 0.01; discordant [4, 2]) | 208 (145/63) | +0.00962 [-0.0144, +0.0337] | +0.0069 / +0.0159 | 0.34 | 0.93 | **NOT SUPPORTED** |
| C26-H2 A2 (CODI-GPT-2 × GSM8K, t5): swap_V2 yields V2's answer more than codeV2_only (0.02 vs 0.00; discordant [4, 0]) | 208 (145/63) | +0.0192 [+0.00481, +0.0385] | +0.0207 / +0.0159 | 0.062 | 0.25 | **PARTIAL** |
| C26-H3 A2 (CODI-GPT-2 × GSM8K, t5): under swap_V2 the answer is V2's more often than V1's (0.02 vs 0.25; discordant [4, 52]) | 208 (145/63) | -0.231 [-0.293, -0.168] | -0.234 / -0.222 | 1 | 1 | **REVERSED** |

## Answer rates (V2 / V1 / clean)

| arm | n | full | swap_V2 | swap_V1 | swap_rand | codeV2_only | das_V2 | swap_V2_nat |
|---|---|---|---|---|---|---|---|---|
| C21 GPT-2 Coconut × GSM8K, t2 | 156 | 0.000 / 1.000 / 0.000 | 0.128 / 0.103 / 0.660 | 0.000 / 0.474 / 0.442 | 0.000 / 0.038 / 0.923 | 0.013 / 0.000 / 0.974 | 0.846 / 0.019 / 0.051 | 0.840 / 0.038 / 0.032 |
| A2 CODI-GPT-2 × GSM8K, t5 | 208 | 0.000 / 1.000 / 0.000 | 0.019 / 0.250 / 0.649 | 0.005 / 0.433 / 0.452 | 0.010 / 0.077 / 0.856 | 0.000 / 0.000 / 0.995 | 0.279 / 0.005 / 0.587 | 0.471 / 0.058 / 0.322 |

- **C21**: unit status {'ok': 156, 'v2_not_correct': 31, 'no_v2_edit': 11}; median log p (V2, V1) {'swap_V2': {'V2': -7.198505401611328, 'V1': -4.871385097503662}, 'swap_rand': {'V2': -11.143862247467041, 'V1': -8.45723819732666}, 'codeV2_only': {'V2': -12.851509094238281, 'V1': -13.434526920318604}, 'swap_V1': {'V2': -9.341769695281982, 'V1': -0.9470758736133575}}; median cos(c1, c2) 0.538; median cos(attack code, c1) 0.706; median ‖c2‖/‖Pδ‖ 3.210
- **A2**: unit status {'v2_not_correct': 37, 'ok': 208, 'no_v2_edit': 12}; median log p (V2, V1) {'swap_V2': {'V2': -6.927720308303833, 'V1': -2.098385810852051}, 'swap_rand': {'V2': -9.616100311279297, 'V1': -5.069744825363159}, 'codeV2_only': {'V2': -12.52361011505127, 'V1': -12.699824333190918}, 'swap_V1': {'V2': -8.314902782440186, 'V1': -1.0804256796836853}}; median cos(c1, c2) 0.504; median cos(attack code, c1) 0.661; median ‖c2‖/‖Pδ‖ 4.398

Everything except H1–H3 per arm is exploratory.
