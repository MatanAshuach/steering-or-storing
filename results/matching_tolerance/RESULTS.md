# C46 — sensitivity of the excess to the matching tolerance (results)

Pre-registered. Stored C34 expansion records; no forward passes.

## A. Stricter acceptance (max / trace tolerance; first row = registered rule)

| model | tolerance | included questions | mean excess [95% CI] | p (pooled) | verdict |
|---|---|---|---|---|---|
| GPT-2 Coconut | 0.25/0.1 | 67 / 70 | 0.272 [0.239, 0.305] | 1.64e-12 | STRONG |
| GPT-2 Coconut | 0.15/0.1 | 67 / 70 | 0.272 [0.239, 0.305] | 1.64e-12 | STRONG |
| GPT-2 Coconut | 0.1/0.05 | 63 / 70 | 0.273 [0.238, 0.307] | 7.74e-12 | STRONG |
| CODI-GPT-2 | 0.25/0.1 | 60 / 60 | 0.143 [0.125, 0.162] | 9.97e-12 | STRONG |
| CODI-GPT-2 | 0.15/0.1 | 60 / 60 | 0.143 [0.125, 0.162] | 9.97e-12 | STRONG |
| CODI-GPT-2 | 0.1/0.05 | 60 / 60 | 0.143 [0.125, 0.162] | 9.97e-12 | STRONG |
| Llama-1B Coconut | 0.25/0.1 | 42 / 60 | 0.0861 [0.0658, 0.107] | 1.5e-09 | STRONG |
| Llama-1B Coconut | 0.15/0.1 | 17 / 60 | 0.104 [0.0732, 0.133] | 3.81e-05 | STRONG |
| Llama-1B Coconut | 0.1/0.05 | 6 / 60 | 0.132 [0.0998, 0.171] | 0.0156 | SUPPORTED |

## B. Excess against match quality (registered inclusions; Spearman)

| model | ρ(excess, mean err_max of accepted candidates) | ρ(excess, gain-model error) | change of mean excess under the strictest pair |
|---|---|---|---|
| GPT-2 Coconut | 0.00399 | 0.168 | 0.467% |
| CODI-GPT-2 | -0.138 | -0.0232 | 0% |
| Llama-1B Coconut | -0.212 | -0.212 | 52.8% |
