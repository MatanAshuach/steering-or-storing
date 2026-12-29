# C5 — How perturbations propagate through the latent loop (results)

Pre-registered; analysis code written before the results were seen.

## gpt2_coconut (200 units)

Random directions: median gain G_{t→6} = d_6 / ε (relative deviation of thought 6 per unit relative perturbation) / share of units whose answer changes:

| t | ε = 0.01 | ε = 0.03 | ε = 0.1 | ε = 0.3 |
|---|---|---|---|---|
| 1 | 0.0558 / 0.00 | 0.0559 / 0.00 | 0.056 / 0.01 | 0.0565 / 0.01 |
| 2 | 0.0398 / 0.00 | 0.0399 / 0.00 | 0.0408 / 0.01 | 0.0445 / 0.02 |
| 3 | 0.0403 / 0.00 | 0.0405 / 0.00 | 0.041 / 0.00 | 0.0422 / 0.01 |
| 4 | 0.104 / 0.00 | 0.105 / 0.00 | 0.106 / 0.00 | 0.113 / 0.01 |
| 5 | 0.132 / 0.00 | 0.133 / 0.00 | 0.133 / 0.00 | 0.144 / 0.01 |

Input (operand embeddings) perturbation: median relative deviation of thoughts 1 / 2 / 6 per unit ε; answer changes:

- ε = 0.01: 0.014 / 0.0203 / 0.0121; changed 0.00
- ε = 0.03: 0.014 / 0.0212 / 0.0115; changed 0.00
- ε = 0.1: 0.0137 / 0.0225 / 0.0121; changed 0.00
- ε = 0.3: 0.0138 / 0.0214 / 0.0117; changed 0.00

Local Jacobian: median σ_max(J_{t→6}) (relative units) vs median random linear gain at ε = 0.01, and anisotropy (per-unit ratio):

- t = 1: σ_max 1.01, random gain 0.0558, anisotropy 17.7; S2 violations (σ_max < random gain) 0.00
- t = 2: σ_max 0.628, random gain 0.0398, anisotropy 15.2; S2 violations (σ_max < random gain) 0.00
- t = 4: σ_max 1.68, random gain 0.104, anisotropy 16.1; S2 violations (σ_max < random gain) 0.00

Adversarial (C1) vs random directions, matched norm (medians over units with a C1 success at t):

| t | ε | Δlog P(gold) adversarial | random | d_6 adversarial | random |
|---|---|---|---|---|---|
| 1 | 0.01 | -9.04e-06 | -2.98e-08 | 0.00266 | 0.000559 |
| 1 | 0.03 | -3.55e-05 | -5.96e-08 | 0.0084 | 0.00168 |
| 1 | 0.1 | -0.000478 | -5.07e-07 | 0.0406 | 0.00562 |
| 1 | 0.3 | -5.19 | -2.02e-05 | 0.351 | 0.017 |
| 2 | 0.01 | -8.88e-06 | -1.49e-08 | 0.00252 | 0.000398 |
| 2 | 0.03 | -4.41e-05 | -5.96e-08 | 0.00816 | 0.0012 |
| 2 | 0.1 | -0.0011 | -7.9e-07 | 0.045 | 0.00408 |
| 2 | 0.3 | -8.52 | -3.3e-05 | 0.274 | 0.0134 |
| 3 | 0.01 | -2.09e-06 | +0 | 0.00149 | 0.000403 |
| 3 | 0.03 | -7.51e-06 | -1.49e-08 | 0.00483 | 0.00121 |
| 3 | 0.1 | -4.5e-05 | -8.94e-08 | 0.0213 | 0.0041 |
| 3 | 0.3 | -2.12 | -1.19e-06 | 0.392 | 0.0127 |
| 4 | 0.01 | -7.68e-06 | +0 | 0.00443 | 0.00104 |
| 4 | 0.03 | -3.22e-05 | -2.98e-08 | 0.0144 | 0.00314 |
| 4 | 0.1 | -0.000706 | -5.96e-07 | 0.0676 | 0.0106 |
| 4 | 0.3 | -7.24 | -2.43e-05 | 0.429 | 0.034 |
| 5 | 0.01 | -4.88e-06 | +0 | 0.00539 | 0.00132 |
| 5 | 0.03 | -1.88e-05 | -1.49e-08 | 0.017 | 0.00398 |
| 5 | 0.1 | -0.000214 | -2.68e-07 | 0.0689 | 0.0133 |
| 5 | 0.3 | -3.5 | -1.62e-05 | 0.328 | 0.0431 |

## codi_gpt2 (200 units)

Random directions: median gain G_{t→6} = d_6 / ε (relative deviation of thought 6 per unit relative perturbation) / share of units whose answer changes:

| t | ε = 0.01 | ε = 0.03 | ε = 0.1 | ε = 0.3 |
|---|---|---|---|---|
| 1 | 0.431 / 0.00 | 0.151 / 0.00 | 0.0536 / 0.00 | 0.0359 / 0.02 |
| 2 | 0.441 / 0.00 | 0.158 / 0.00 | 0.0718 / 0.00 | 0.0599 / 0.01 |
| 3 | 0.436 / 0.00 | 0.15 / 0.00 | 0.0574 / 0.00 | 0.0395 / 0.01 |
| 4 | 0.445 / 0.00 | 0.175 / 0.00 | 0.0957 / 0.00 | 0.0939 / 0.01 |
| 5 | 0.429 / 0.00 | 0.195 / 0.00 | 0.137 / 0.00 | 0.169 / 0.01 |

Input (operand embeddings) perturbation: median relative deviation of thoughts 1 / 2 / 6 per unit ε; answer changes:

- ε = 0.01: 0.374 / 0.478 / 0.495; changed 0.00
- ε = 0.03: 0.127 / 0.158 / 0.172; changed 0.00
- ε = 0.1: 0.0412 / 0.0493 / 0.0505; changed 0.00
- ε = 0.3: 0.0171 / 0.0188 / 0.0195; changed 0.00

Local Jacobian: median σ_max(J_{t→6}) (relative units) vs median random linear gain at ε = 0.01, and anisotropy (per-unit ratio):

- t = 1: σ_max 0.639, random gain 0.431, anisotropy 1.45; S2 violations (σ_max < random gain) 0.24
- t = 2: σ_max 1.11, random gain 0.441, anisotropy 2.46; S2 violations (σ_max < random gain) 0.01
- t = 4: σ_max 1.72, random gain 0.445, anisotropy 3.99; S2 violations (σ_max < random gain) 0.00

## llama_coconut (200 units)

Random directions: median gain G_{t→6} = d_6 / ε (relative deviation of thought 6 per unit relative perturbation) / share of units whose answer changes:

| t | ε = 0.01 | ε = 0.03 | ε = 0.1 | ε = 0.3 |
|---|---|---|---|---|
| 1 | 0.588 / 0.00 | 0.588 / 0.00 | 0.588 / 0.00 | 0.585 / 0.01 |
| 2 | 0.583 / 0.00 | 0.583 / 0.00 | 0.582 / 0.00 | 0.58 / 0.00 |
| 3 | 0.616 / 0.00 | 0.616 / 0.00 | 0.615 / 0.00 | 0.612 / 0.00 |
| 4 | 0.681 / 0.00 | 0.681 / 0.00 | 0.681 / 0.00 | 0.676 / 0.00 |
| 5 | 0.797 / 0.00 | 0.797 / 0.00 | 0.796 / 0.00 | 0.786 / 0.00 |

Input (operand embeddings) perturbation: median relative deviation of thoughts 1 / 2 / 6 per unit ε; answer changes:

- ε = 0.01: 0.04 / 0.0397 / 0.0393; changed 0.00
- ε = 0.03: 0.0375 / 0.0367 / 0.0364; changed 0.00
- ε = 0.1: 0.0386 / 0.0378 / 0.0373; changed 0.00
- ε = 0.3: 0.0432 / 0.0421 / 0.0407; changed 0.00

Local Jacobian: median σ_max(J_{t→6}) (relative units) vs median random linear gain at ε = 0.01, and anisotropy (per-unit ratio):

- t = 1: σ_max 3.1, random gain 0.588, anisotropy 5.09; S2 violations (σ_max < random gain) 0.00
- t = 2: σ_max 2.46, random gain 0.583, anisotropy 4.14; S2 violations (σ_max < random gain) 0.00
- t = 4: σ_max 1.64, random gain 0.681, anisotropy 2.38; S2 violations (σ_max < random gain) 0.00

## Hypotheses

Signed so that > 0 = predicted direction (H3 two-sided: > 0 = amplification).

| hypothesis | n (test/valid) | mean diff [95% CI] | mean test / valid | p (pooled) | p (Holm) | verdict |
|---|---|---|---|---|---|---|
| C5-H3 (gpt2_coconut): mean log G_(t→6) at ε = 0.01 vs 0 (two-sided) | 200 (120/80) | -2.7 [-2.74, -2.66] | -2.72 / -2.69 | 1.4e-34 | 4.3e-34 | **DIFFERENCE DETECTED (damping)** |
| C5-H1 (gpt2_coconut): Δlog P(gold), random − adversarial direction | 200 (120/80) | +1.54 [+1.45, +1.63] | +1.52 / +1.57 | 7.2e-35 | 3.6e-34 | **STRONG** |
| C5-H2 (gpt2_coconut): d_6, adversarial − random direction | 200 (120/80) | +0.117 [+0.112, +0.122] | +0.114 / +0.122 | 7.2e-35 | 3.6e-34 | **STRONG** |
| C5-H3 (codi_gpt2): mean log G_(t→6) at ε = 0.01 vs 0 (two-sided) | 200 (120/80) | -0.835 [-0.859, -0.812] | -0.841 / -0.826 | 1.4e-34 | 4.3e-34 | **DIFFERENCE DETECTED (damping)** |
| C5-H3 (llama_coconut): mean log G_(t→6) at ε = 0.01 vs 0 (two-sided) | 200 (120/80) | -0.433 [-0.44, -0.426] | -0.432 / -0.435 | 1.4e-34 | 4.3e-34 | **DIFFERENCE DETECTED (damping)** |
