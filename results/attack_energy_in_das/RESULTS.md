# C21 — Does a minimal thought attack write the value code? (results)

Pre-registered; analysis written before any C21 quantity was computed. C1's successful thought-2 attacks on GPT-2 Coconut, decomposed with the Exp 22 DAS value code (P, 16-dim) vs a random 16-dim subspace (P_r).

Validity: {'G1_orthonormal': True, 'G2_zero_is_clean': True, 'G3_delta_reproduces_target': True}; δ reproduces C1's target on 1.000 of units.

## Confirmatory hypotheses

| hypothesis | n (test/valid) | mean diff [95% CI] | mean test / valid | p (pooled) | p (Holm) | verdict |
|---|---|---|---|---|---|---|
| C21-H1: E1 attack energy in the value code > in a random 16-dim subspace | 198 (132/66) | +0.363 [+0.349, +0.377] | +0.37 / +0.35 | 1.5e-34 | 4.6e-34 | **STRONG** |
| C21-H2: value-code component alone reaches the target more than a random component alone (0.01 vs 0.00; discordant [1, 0]) | 198 (132/66) (0.01 vs 0.00; discordant [1, 0]) | +0.00505 [+0, +0.0152] | +0.00758 / +0 | 0.5 | 0.5 | **NOT SUPPORTED** |
| C21-H3: removing the value code breaks the attack more than removing a random subspace (0.90 vs 0.02; discordant [175, 0]) | 198 (132/66) (0.90 vs 0.02; discordant [175, 0]) | +0.884 [+0.838, +0.924] | +0.924 / +0.803 | 2.1e-53 | 8.4e-53 | **STRONG** |
| C21-H4: value-code energy larger for E1 (step-1 targets) than E2 (step-2 targets) | 364 (247/117) | +0.00834 [—, —] | +0.0142 / -0.00336 | 0.25 | 0.5 | **NOT SUPPORTED** |

## Descriptive (median [95% CI])

| quantity | E1 (step-1 target) | E2 (step-2 target) |
|---|---|---|
| f_P | 0.402 [0.378, 0.42] | 0.393 [0.377, 0.404] |
| f_Pr | 0.021 [0.0197, 0.0222] | 0.0195 [0.0179, 0.0209] |
| f_nat_P | 0.284 [0.266, 0.301] | 0.125 [0.112, 0.139] |
| f_nat_Pr | 0.0208 [0.0194, 0.0221] | 0.0206 [0.0194, 0.0217] |
| cos_value | 0.671 [0.641, 0.712] | 0.0931 [0.0105, 0.156] |
| ratio_value | 0.302 [0.286, 0.318] | 4.34 [3.58, 5.84] |
| target rate with full | 1.000 | 1.000 |
| target rate with P | 0.005 | 0.000 |
| target rate with notP | 0.015 | 0.024 |
| target rate with Pr | 0.000 | 0.000 |
| target rate with notPr | 0.899 | 0.873 |
| clean answer restored by notP | 0.960 | 0.934 |

f = share of the vector's squared norm inside the subspace (random expectation 16/768 = 0.021). cos_value = cosine between the attack's and the natural edit's value-code components.

Figures: `fig_energy.png`, `fig_causal.png`. Everything except H1–H4 is exploratory.
