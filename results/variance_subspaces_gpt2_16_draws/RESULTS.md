# C47 — the DAS code against natural-variation (PCA) subspaces (results)

Pre-registered. Models without measurements are pending.

## GPT-2 Coconut

Variance explained by the top 16 directions: pca_z 0.635, pca_d 0.619; by the code: 0.234 of state variance, 0.288 of value-difference variance. Overlap with the code: pca_z 0.4, pca_d 0.491.

| hypothesis | n (test/valid) | mean diff [95% CI] | mean test / valid | p (pooled) | p (Holm) | verdict |
|---|---|---|---|---|---|---|
| C47-H1-z (GPT-2 Coconut): excess(code) > excess(pca_z) | 6 (4/2) | +0.192 [+0.106, +0.276] | +0.223 / +0.128 | 0.016 | 0.021 | **SUPPORTED** |
| C47-H1-d (GPT-2 Coconut): excess(code) > excess(pca_d) | 12 (7/5) | +0.105 [+0.0289, +0.17] | +0.104 / +0.107 | 0.01 | 0.021 | **SUPPORTED** |

| subspace | raw share, all units | excess over own matched controls (questions) | code excess, same questions |
|---|---|---|---|
| code | 0.385 [0.369, 0.4] | (C34X) | |
| pca_z | 0.174 [0.165, 0.183] | 0.0699 [0.0253, 0.12] (7/70) | 0.262 |
| pca_d | 0.199 [0.189, 0.209] | 0.101 [0.0588, 0.142] (13/70) | 0.207 |

