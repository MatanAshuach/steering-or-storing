# C27 — Value-code analysis on Llama-1B Coconut (results)

Pre-registered.

Gates: {'G0_native_agreement': 1.0, 'G1_zero_is_clean': 1.0, 'G2_orthonormal': True, 'G3_construction_max_err': 2.7399376677934094e-14, 'G4_subspace_valid': True}

DAS: {'t_star': 1, 'selection': {'1': 0.11063829787234042, '2': 0.08936170212765958, '3': 0.059574468085106386, '4': 0.02127659574468085, '5': 0.00851063829787234, '6': 0.00425531914893617}, 'dev_iia': 0.25957446808510637, 'random_dev_iia': 0.0, 'n_train': 2124, 'n_dev': 235, 'hidden': 2048}

## Confirmatory hypotheses

| hypothesis | n (test/valid) | mean diff [95% CI] | mean test / valid | p (pooled) | p (Holm) | verdict |
|---|---|---|---|---|---|---|
| C27-H1: attack energy share in the value code > random 16-dim | 192 (134/58) | +0.185 [+0.175, +0.194] | +0.183 / +0.189 | 1.5e-33 | 4.4e-33 | **STRONG** |
| C27-H2: removing random 16-dim keeps the attack more than removing the code | 192 (134/58) | +0.641 [+0.578, +0.708] | +0.679 / +0.552 | 9.4e-38 | 3.8e-37 | **STRONG** |
| C27-H3: energy-matched removal keeps the attack more than code removal (both at full norm) | 192 (134/58) | +0.0625 [+0.0312, +0.099] | +0.0746 / +0.0345 | 0.00024 | 0.00049 | **STRONG** |
| C27-H4: swap_V2 yields V2's answer more than swap_rand | 151 (103/48) | +0.00662 [+0, +0.0199] | +0.00971 / +0 | 0.5 | 0.5 | **NOT SUPPORTED** |

## Descriptive

```
{
 "units": [
  {
   "split": "test",
   "both_correct": 248,
   "E1": 134,
   "native_agreement_first60": 1.0
  },
  {
   "split": "valid",
   "both_correct": 112,
   "E1": 58,
   "native_agreement_first60": 1.0
  }
 ],
 "attacked": 192,
 "attack_success": 1.0,
 "causal_E1": 192,
 "median_eps": 0.28,
 "median_f_P": 0.18528735660103401,
 "median_f_Pr": 0.007140938140311614,
 "target_rates": {
  "full": 1.0,
  "P": 0.0,
  "notP": 0.265625,
  "Pr": 0.0,
  "notPr": 0.90625
 },
 "controls_feasible": {
  "notP_rescaled": 0.4895833333333333,
  "em_rand": 0.296875,
  "em_pca": 0.2604166666666667,
  "em_rand_rescaled": 0.5520833333333334,
  "em_pca_rescaled": 0.4791666666666667
 },
 "swap_n": 151,
 "swap_V2_hit": {
  "swap_V2": 0.006622516556291391,
  "swap_V1": 0.006622516556291391,
  "swap_rand": 0.0,
  "codeV2_only": 0.0,
  "das_V2": 0.33112582781456956
 },
 "swap_V2_gives_V1": 0.37748344370860926
}
```

Everything except H1–H4 is exploratory.
