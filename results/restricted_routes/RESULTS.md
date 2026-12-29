# C32 — Price of the semantic route (results)

Pre-registered.

Gates: {'C21': {'G1_zero_ok': 1.0, 'G2_basis_err_max': 7.993605777301127e-15, 'G3_free_success': 1.0, 'G4_family_target_ok': 1.0}, 'A2': {'G1_zero_ok': 1.0, 'G2_basis_err_max': 6.328271240363392e-15, 'G3_free_success': 1.0, 'G4_family_target_ok': 1.0}}

Gates passed: {'C21': {'G1': True, 'G2': True, 'G3': True, 'G4': True}, 'A2': {'G1': True, 'G2': True, 'G3': True, 'G4': True}}

## Confirmatory hypotheses

ε hypotheses: mean difference in log ε* (censored at 2.26). Transfer hypotheses: mean difference in per-unit transfer rate (rates a / b in parentheses).

| hypothesis | n (test/valid) | mean diff [95% CI] | mean test / valid | p (pooled) | p (Holm) | verdict |
|---|---|---|---|---|---|---|
| C32-H1 C21 (GPT-2 Coconut × GSM8K, t2): log eps*(das) > log eps*(free) | 198 (132/66) | +0.393 [+0.357, +0.428] | +0.386 / +0.408 | 3.0e-31 | 2.1e-30 | **STRONG** |
| C32-H2 C21 (GPT-2 Coconut × GSM8K, t2): log eps*(rand16) > log eps*(das) | 198 (132/66) | +1.54 [+1.49, +1.59] | +1.56 / +1.5 | 2.3e-34 | 1.9e-33 | **STRONG** |
| C32-H3 C21 (GPT-2 Coconut × GSM8K, t2): log eps*(das) > log eps*(jtop) | 198 (132/66) | -0.13 [-0.191, -0.072] | -0.125 / -0.141 | 1 | 1 | **REVERSED** |
| C32-H4 C21 (GPT-2 Coconut × GSM8K, t2): transfer(das) > transfer(free) (0.46 vs 0.35) | 98 (64/34) | +0.114 [+0.0464, +0.184] | +0.121 / +0.0995 | 0.0018 | 0.009 | **STRONG** |
| C32-H5 C21 (GPT-2 Coconut × GSM8K, t2): transfer(das) > transfer(jtop) (0.46 vs 0.30) | 97 (64/33) | +0.154 [+0.0866, +0.227] | +0.156 / +0.15 | 3.7e-05 | 0.00022 | **STRONG** |
| C32-H1 A2 (CODI-GPT-2 × GSM8K, t5): log eps*(das) > log eps*(free) | 257 (178/79) | +0.755 [+0.709, +0.801] | +0.754 / +0.756 | 1.7e-44 | 1.7e-43 | **STRONG** |
| C32-H2 A2 (CODI-GPT-2 × GSM8K, t5): log eps*(rand16) > log eps*(das) | 257 (178/79) | +1.65 [+1.59, +1.71] | +1.64 / +1.67 | 1.1e-43 | 9.7e-43 | **STRONG** |
| C32-H3 A2 (CODI-GPT-2 × GSM8K, t5): log eps*(das) > log eps*(jtop) | 257 (178/79) | -0.863 [-0.955, -0.774] | -0.852 / -0.889 | 1 | 1 | **REVERSED** |
| C32-H4 A2 (CODI-GPT-2 × GSM8K, t5): transfer(das) > transfer(free) (0.22 vs 0.17) | 116 (79/37) | +0.0437 [-0.00374, +0.0889] | +0.0304 / +0.0721 | 0.04 | 0.12 | **SUPPORTED** |
| C32-H5 A2 (CODI-GPT-2 × GSM8K, t5): transfer(das) > transfer(jtop) (0.18 vs 0.09) | 65 (43/22) | +0.0821 [+0.0197, +0.147] | +0.0411 / +0.162 | 0.01 | 0.041 | **SUPPORTED** |

## C21: GPT-2 Coconut × GSM8K, t2 (n = 198; with question variants 105; with ≥ 1 valid continuation 98)

| route | success | median ε* (censored) [95% CI] | median f_P | median ρ_code | median ρ_traj | mean transfer (n) |
|---|---|---|---|---|---|---|
| free | 1 | 0.2 [0.2, 0.2] | 0.402 | 0.842 | 0.693 | 0.346 (98) |
| das | 0.995 | 0.28 [0.28, 0.28] | 1 | 0.711 | 0.533 | 0.459 (98) |
| rand16 | 0.692 | 1.6 [1.13, 1.6] | 0.0264 | 0.958 | 0.832 | 0.265 (72) |
| jtop | 0.965 | 0.28 [0.28, 0.4] | 0.294 | 0.846 | 0.711 | 0.305 (97) |
| perp | 1 | 0.28 [0.28, 0.28] | 5.4e-32 | 1 | 0.773 | 0.233 (98) |

- Reference transfer: natural code c1 at natural magnitude 0.725; random vector at the free δ's norm 0. Median overlap of V16 with the code 0.197 (random 0.0208).
- Exploratory perp − free (log ε*): {'median': 0.33647223662121295, 'mean': 0.2514801404678681, 'p_two_sided': 9.459078646480164e-24}
- Exploratory success McNemar: {'success das > rand16': {'discordant': [60, 0], 'p': 8.673617379884035e-19}, 'success jtop > das': {'discordant': [0, 6], 'p': 1.0}, 'success free > perp': {'discordant': [0, 0], 'p': 1.0}}
- R1 (60 steps per budget): {'das': {'n': 40, 'median_log_change_k60_minus_k20': 0.0, 'share_lower_with_k60': 0.05, 'median_eps_k60': 0.28, 'median_eps_free_same_units': 0.2}, 'rand16': {'n': 40, 'median_log_change_k60_minus_k20': 0.0, 'share_lower_with_k60': 0.075, 'median_eps_k60': 1.3446189051177289, 'median_eps_free_same_units': 0.2}}

## A2: CODI-GPT-2 × GSM8K, t5 (n = 257; with question variants 132; with ≥ 1 valid continuation 119)

| route | success | median ε* (censored) [95% CI] | median f_P | median ρ_code | median ρ_traj | mean transfer (n) |
|---|---|---|---|---|---|---|
| free | 1 | 0.2 [0.2, 0.2] | 0.204 | 0.889 | 1.11 | 0.175 (119) |
| das | 0.961 | 0.4 [0.4, 0.4] | 1 | 0.801 | 0.845 | 0.216 (116) |
| rand16 | 0.0895 | 2.26 [2.26, 2.26] | 0.024 | 1.01 | 2.03 | 0.0455 (11) |
| jtop | 0.58 | 1.13 [0.8, 1.6] | 0.135 | 0.925 | 1.4 | 0.0931 (65) |
| perp | 1 | 0.2 [0.2, 0.2] | 6.13e-32 | 1 | 1.25 | 0.168 (119) |

- Reference transfer: natural code c1 at natural magnitude 0.178; random vector at the free δ's norm 0. Median overlap of V16 with the code 0.0999 (random 0.0208).
- Exploratory perp − free (log ε*): {'median': 0.0, 'mean': 0.13846678952759078, 'p_two_sided': 3.6650839904192876e-19}
- Exploratory success McNemar: {'success das > rand16': {'discordant': [224, 0], 'p': 3.7092061506874214e-68}, 'success jtop > das': {'discordant': [0, 98], 'p': 1.0}, 'success free > perp': {'discordant': [0, 0], 'p': 1.0}}
- R1 (60 steps per budget): {'das': {'n': 40, 'median_log_change_k60_minus_k20': 0.0, 'share_lower_with_k60': 0.025, 'median_eps_k60': 0.4, 'median_eps_free_same_units': 0.2}, 'rand16': {'n': 40, 'median_log_change_k60_minus_k20': 0.0, 'share_lower_with_k60': 0.025, 'median_eps_k60': 2.26, 'median_eps_free_same_units': 0.2}}

Everything except H1–H5 per arm is exploratory.
