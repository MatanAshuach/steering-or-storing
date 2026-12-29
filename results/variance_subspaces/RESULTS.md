# C47 — the DAS code against natural-variation (PCA) subspaces (results)

Pre-registered. Models without measurements are pending.

## GPT-2 Coconut

Variance explained by the top 16 directions: pca_z 0.635, pca_d 0.619; by the code: 0.234 of state variance, 0.288 of value-difference variance. Overlap with the code: pca_z 0.4, pca_d 0.491.

| hypothesis | n (test/valid) | mean diff [95% CI] | mean test / valid | p (pooled) | p (Holm) | verdict |
|---|---|---|---|---|---|---|
| C47-H1-z (GPT-2 Coconut): excess(code) > excess(pca_z) | 2 (1/1) | +0.0973 [+0.0369, +0.158] | +0.158 / +0.0369 | 0.25 | 0.5 | **NOT SUPPORTED** |
| C47-H1-d (GPT-2 Coconut): excess(code) > excess(pca_d) | 2 (1/1) | +0.231 [+0.147, +0.315] | +0.315 / +0.147 | 0.25 | 0.5 | **NOT SUPPORTED** |

| subspace | raw share, all units | excess over own matched controls (questions) | code excess, same questions |
|---|---|---|---|
| code | 0.385 [0.37, 0.399] | (C34X) | |
| pca_z | 0.174 [0.165, 0.184] | -0.00534 [-0.013, 0.00227] (2/70) | 0.092 |
| pca_d | 0.199 [0.189, 0.208] | 0.176 [0.147, 0.205] (3/70) | 0.407 |

## CODI-GPT-2

Variance explained by the top 16 directions: pca_z 0.749, pca_d 0.715; by the code: 0.365 of state variance, 0.416 of value-difference variance. Overlap with the code: pca_z 0.468, pca_d 0.543.

| hypothesis | n (test/valid) | mean diff [95% CI] | mean test / valid | p (pooled) | p (Holm) | verdict |
|---|---|---|---|---|---|---|
| C47-H1-z (CODI-GPT-2): excess(code) > excess(pca_z) | 60 (44/16) | +0.0913 [+0.0735, +0.109] | +0.105 / +0.0543 | 2.6e-10 | 2.6e-10 | **STRONG** |
| C47-H1-d (CODI-GPT-2): excess(code) > excess(pca_d) | 60 (44/16) | +0.0933 [+0.0774, +0.109] | +0.106 / +0.0583 | 1.9e-11 | 3.8e-11 | **STRONG** |

| subspace | raw share, all units | excess over own matched controls (questions) | code excess, same questions |
|---|---|---|---|
| code | 0.2 [0.193, 0.206] | (C34X) | |
| pca_z | 0.0973 [0.0929, 0.102] | 0.0515 [0.0403, 0.0631] (60/60) | 0.143 |
| pca_d | 0.0965 [0.092, 0.101] | 0.0495 [0.0385, 0.0607] (60/60) | 0.143 |

## Llama-1B Coconut

Variance explained by the top 16 directions: pca_z 0.432, pca_d 0.465; by the code: 0.266 of state variance, 0.312 of value-difference variance. Overlap with the code: pca_z 0.53, pca_d 0.605.

| hypothesis | n (test/valid) | mean diff [95% CI] | mean test / valid | p (pooled) | p (Holm) | verdict |
|---|---|---|---|---|---|---|
| C47-H1-z (Llama-1B Coconut): excess(code) > excess(pca_z) | 39 (28/11) | +0.0649 [+0.0454, +0.0847] | +0.0646 / +0.0657 | 1.3e-07 | 2.6e-07 | **STRONG** |
| C47-H1-d (Llama-1B Coconut): excess(code) > excess(pca_d) | 35 (24/11) | +0.0745 [+0.0521, +0.0966] | +0.0737 / +0.0763 | 4.3e-07 | 4.3e-07 | **STRONG** |

| subspace | raw share, all units | excess over own matched controls (questions) | code excess, same questions |
|---|---|---|---|
| code | 0.193 [0.183, 0.202] | (C34X) | |
| pca_z | 0.0827 [0.0781, 0.0881] | 0.0246 [0.0153, 0.0347] (55/60) | 0.0896 |
| pca_d | 0.0697 [0.0644, 0.0753] | 0.0141 [0.00104, 0.0285] (43/60) | 0.0885 |

