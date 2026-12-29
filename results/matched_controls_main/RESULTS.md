# C34 expansion — gain-matched control on new questions and models (results)

Registered.

Match quality C21: {"questions": 70, "feasible": 67, "model_ok": 70, "model_err_max": 0.009455925399562411, "gm_accepted": 268, "gm_total": 280, "gm_err_max_worst_accepted": 0.13894543298455697, "included": 67, "zero_ok": 1.0, "E2_reproduced": [70, 70]}

Match quality A2: {"questions": 60, "feasible": 60, "model_ok": 60, "model_err_max": 0.00569008954297331, "gm_accepted": 240, "gm_total": 240, "gm_err_max_worst_accepted": 0.09592015969086344, "included": 60, "zero_ok": 1.0, "E2_reproduced": [60, 60]}

Match quality L1: {"questions": 60, "feasible": 60, "model_ok": 59, "model_err_max": 0.15263500931156354, "gm_accepted": 168, "gm_total": 240, "gm_err_max_worst_accepted": 0.2466312022777535, "included": 42, "zero_ok": 1.0, "E2_reproduced": [0, 0]}

## Confirmatory hypotheses

| hypothesis | n (test/valid) | mean diff [95% CI] | mean test / valid | p (pooled) | p (Holm) | verdict |
|---|---|---|---|---|---|---|
| C34X-H1 C21 (GPT-2 Coconut × GSM8K, t2): excess concentration e(E1) > 0 | 67 (46/21) | +0.272 [+0.239, +0.305] | +0.281 / +0.252 | 1.6e-12 | 1.5e-11 | **STRONG** |
| C34X-H2 C21 (GPT-2 Coconut × GSM8K, t2): log eps*(gm16) > log eps*(das) | 67 (46/21) | +1.15 [+1.01, +1.28] | +1.22 / +0.994 | 2.4e-12 | 1.9e-11 | **STRONG** |
| C34X-H3 C21 (GPT-2 Coconut × GSM8K, t2): transfer(das) > transfer(gm16) | 40 (27/13) | +0.297 [+0.18, +0.427] | +0.394 / +0.0962 | 1.0e-05 | 3.1e-05 | **STRONG** |
| C34X-H1 A2 (CODI-GPT-2 × GSM8K, t5): excess concentration e(E1) > 0 | 60 (44/16) | +0.143 [+0.125, +0.162] | +0.149 / +0.126 | 1.0e-11 | 7.0e-11 | **STRONG** |
| C34X-H2 A2 (CODI-GPT-2 × GSM8K, t5): log eps*(gm16) > log eps*(das) | 60 (44/16) | +1.54 [+1.39, +1.68] | +1.51 / +1.6 | 1.3e-11 | 8.0e-11 | **STRONG** |
| C34X-H3 A2 (CODI-GPT-2 × GSM8K, t5): transfer(das) > transfer(gm16) | 6 (5/1) | +0.1 [+0, +0.233] | +0.12 / +0 | 0.25 | 0.25 | **NOT SUPPORTED** |
| C34X-H1 L1 (Llama-1B Coconut × GSM8K, t1): excess concentration e(E1) > 0 | 42 (31/11) | +0.0861 [+0.0658, +0.107] | +0.0869 / +0.0838 | 1.5e-09 | 6.0e-09 | **STRONG** |
| C34X-H2 L1 (Llama-1B Coconut × GSM8K, t1): log eps*(gm16) > log eps*(das) | 42 (31/11) | +0.568 [+0.451, +0.699] | +0.557 / +0.598 | 1.2e-10 | 5.8e-10 | **STRONG** |
| C34X-H3 L1 (Llama-1B Coconut × GSM8K, t1): transfer(das) > transfer(gm16) | 21 (14/7) | +0.114 [+0.0151, +0.232] | +0.181 / -0.019 | 0.055 | 0.11 | **NOT SUPPORTED** |

## Descriptive

- **C21**: {"label": "GPT-2 Coconut \u00d7 GSM8K, t2", "f_das_E1": 0.38866362421652567, "f_gm_E1": 0.11680525952916437, "excess_E2": {"mean": 0.28870721762154067, "ci": [0.25667957575849487, 0.3181224275199888]}, "E1_minus_E2": {"mean": -0.016848852934179353, "ci": [-0.05328014488673213, 0.019248304229073285], "n": 67}, "success_gm16": 0.746268656716418, "success_das": 1.0, "mean_transfer_das_gm16_common": [0.43375, 0.13666666666666666]}
- **A2**: {"label": "CODI-GPT-2 \u00d7 GSM8K, t5", "f_das_E1": 0.19847860968513872, "f_gm_E1": 0.05562870653254201, "excess_E2": {"mean": 0.1498913337025941, "ci": [0.13306326636665608, 0.16673242103565553]}, "E1_minus_E2": {"mean": -0.007041430549997388, "ci": [-0.021779471162807172, 0.007752751219448512], "n": 60}, "success_gm16": 0.11666666666666667, "success_das": 0.95, "mean_transfer_das_gm16_common": [0.19999999999999998, 0.10000000000000002]}
- **L1**: {"label": "Llama-1B Coconut \u00d7 GSM8K, t1", "f_das_E1": 0.18796690379428757, "f_gm_E1": 0.1018517159449076, "excess_E2": null, "E1_minus_E2": null, "success_gm16": 0.8809523809523809, "success_das": 1.0, "mean_transfer_das_gm16_common": [0.1746031746031746, 0.06031746031746031]}
