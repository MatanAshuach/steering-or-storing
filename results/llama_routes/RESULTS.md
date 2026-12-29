# C53 — Llama: restricted routes (Part A) and search effort (Part B) (results)

Registered. Llama-3.2-1B Coconut, thought 1, Figure 4's 42 questions.

## Part A — routes at 20 steps per budget

**Pre-registered reading: NOT NECESSARY (as in the other two models); ordering extends to Llama (H1); H2 REVERSED: max-gain as cheap or cheaper in Llama**

| hypothesis | n (test/valid) | mean diff [95% CI] | mean test / valid | p (pooled) | p (Holm) | verdict |
|---|---|---|---|---|---|---|
| C53-H1 (Llama): log eps(rand16) - log eps(das) > 0 | 42 (31/11) | +1.46 [+1.36, +1.56] | +1.44 / +1.51 | 2.3e-13 | 4.5e-13 | **STRONG** |
| C53-H2 (Llama): log eps(jtop) - log eps(das) > 0 | 42 (31/11) | -0.308 [-0.4, -0.217] | -0.304 / -0.319 | 1 | 1 | **REVERSED** |

| route | success in grid | success at ε = 0.4 | median ε̂ (failure = 2.26) |
|---|---|---|---|
| free | 1.00 | 1.00 | 0.20 |
| perp | 1.00 | 1.00 | 0.28 |
| das | 1.00 | 0.43 | 0.57 |
| jtop | 1.00 | 0.69 | 0.40 |
| gm16 | 0.88 | 0.19 | 0.80 |
| rand16 | 0.19 | 0.00 | 2.26 |

- log ε̂(perp) − log ε̂(free): +0.166 [+0.116, +0.216]; median perp is 1 grid step(s) above free
- overlap of jtop with the DAS subspace: 0.186

## Part B — DAS vs matched route at 20 / 60 / 120 steps

**Pre-registered reading: NO READING (a gate failed; see gates)**

- gates: {"questions": 42, "rebuilt": 42, "G1": 0.9047619047619048, "G2_gm16": 0.8095238095238095, "G2_das": 1.0, "pass": false}

| hypothesis | n (test/valid) | mean diff [95% CI] | mean test / valid | p (pooled) | p (Holm) | verdict |
|---|---|---|---|---|---|---|
| C53-H3 (Llama): log eps(matched) - log eps(DAS) > 0 at k = 120 | 42 (31/11) | +0.559 [+0.444, +0.682] | +0.568 / +0.536 | 1.2e-10 | 1.2e-10 | **DESCRIPTIVE (gate failed; STRONG if read)** |

- R = gap(k120) / gap(k20) = 1.015 [0.969, 1.076]; mean log gap {"20": 0.551, "60": 0.559, "120": 0.559}
- questions improved from k20 to k120: {"das": 2, "gm16": 1}

| k | success ≤ 0.4 (DAS / matched) | success in grid (DAS / matched) | median ε̂ (DAS / matched) | matched cheaper / dearer (sign p) |
|---|---|---|---|---|
| 20 | 0.43 / 0.19 | 1.00 / 0.86 | 0.57 / 0.80 | 1 / 33 (4.1e-09) |
| 60 | 0.43 / 0.19 | 1.00 / 0.88 | 0.57 / 0.80 | 0 / 33 (2.3e-10) |
| 120 | 0.43 / 0.19 | 1.00 / 0.88 | 0.57 / 0.80 | 0 / 33 (2.3e-10) |
