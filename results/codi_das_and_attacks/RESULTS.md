# C23 — Replication of C21 on a second model (results)

Pre-registered.

Validity: {'G2_das_orthonormal': True, 'G4_subspace_valid (DAS dev IIA > random)': True, 'G3_bf16_agreement gsm8k/test': 1.0, 'G3_bf16_agreement gsm8k/valid': 1.0, 'G1_zero_is_clean A2': 1.0}

CODI DAS: t* = 5, dev IIA 0.325 (random 0), position selection {'1': 0.026415094339622643, '2': 0.0, '3': 0.026415094339622643, '4': 0.0, '5': 0.05660377358490566, '6': 0.0}

## Confirmatory hypotheses

| hypothesis | n (test/valid) | mean diff [95% CI] | mean test / valid | p (pooled) | p (Holm) | verdict |
|---|---|---|---|---|---|---|
| C23-H1 A2 (CODI-GPT-2 × GSM8K): attack energy in value code > random 16-dim | 257 (178/79) | +0.18 [+0.173, +0.186] | +0.174 / +0.191 | 3.3e-44 | 3.3e-44 | **STRONG** |
| C23-H2 A2 (CODI-GPT-2 × GSM8K): removing the value code breaks the attack more than removing random | 257 (178/79) | +0.782 [+0.735, +0.833] | +0.742 / +0.873 | 3.1e-61 | 6.2e-61 | **STRONG** |

## Descriptive

- **A2** CODI-GPT-2 × GSM8K (thought 5): units 472, attack success 1, median ε* 0.2, DAS IIA on units 0.307
  - E1 (n=257): f_P 0.204 vs f_Pr 0.0186; natural f_P 0.401; cos 0.659; ratio 0.219; target rates {'full': 1.0, 'P': 0.0, 'notP': 0.08560311284046693, 'Pr': 0.0, 'notPr': 0.867704280155642}
  - E2 (n=215): f_P 0.199; cos 0.294; target rates {'full': 1.0, 'P': 0.0, 'notP': 0.06511627906976744, 'Pr': 0.0, 'notPr': 0.8511627906976744}

Everything except H1/H2 per arm is exploratory.
