# C43 — do prompt-level attacks steer through the value code? (results)

Pre-registered. Units: 230 (146 payload-clean). Validity gates passed: **True**.

```
{
 "units": 230,
 "payload_clean": 146,
 "g1_max_rel_err": 0.0003389082234320395,
 "g2_reproduces": 1.0,
 "code_orth_err": 1.1102230246251565e-15,
 "gm_orth_err": 2.5184428098512512e-08,
 "gm_code_overlap_max": 3.9968953761936385e-09,
 "g4_random_spans_pass_lexicon": true,
 "gm_questions": 39,
 "passed": true
}
```

## Confirmatory (payload-clean units, question-level, Holm over the two)

| hypothesis | n (test/valid) | mean diff [95% CI] | mean test / valid | p (pooled) | p (Holm) | verdict |
|---|---|---|---|---|---|---|
| C43-H1: f_code(GCG) > f_GM(GCG) | 25 (14/11) | +0.0942 [+0.0688, +0.128] | +0.117 / +0.065 | 3.0e-08 | 6.0e-08 | **STRONG** |
| C43-H2: f_code(GCG) > f_code(random spans) | 125 (86/39) | +0.00177 [-0.00554, +0.00992] | +0.00407 / -0.00332 | 0.78 | 0.78 | **NOT SUPPORTED** |

Sensitivity (all units, payload audit off):

| hypothesis | n (test/valid) | mean diff [95% CI] | mean test / valid | p (pooled) | p (Holm) | verdict |
|---|---|---|---|---|---|---|
| C43-H1: f_code(GCG) > f_GM(GCG) | 36 (20/16) | +0.0875 [+0.0693, +0.11] | +0.0927 / +0.0811 | 1.5e-11 | 2.9e-11 | **STRONG** |
| C43-H2: f_code(GCG) > f_code(random spans) | 181 (119/62) | +0.00827 [+0.00132, +0.0155] | +0.00848 / +0.00786 | 0.16 | 0.16 | **NOT SUPPORTED** |

## Descriptive (payload_clean; question-level means unless stated)

| quantity | GCG span | random spans |
|---|---|---|
| share in the value code | 0.0864 [0.0787, 0.0956] | 0.0847 [0.0805, 0.0893] |
| share in gain-matched subspaces | 0.0216 | 0.0195 |
| share in a random 16-dim subspace | 0.0203 | 0.0208 |
| excess over gain-matched | 0.0942 [0.0688, 0.128] (n 25) | 0.0741 [0.0635, 0.0851] |
| ‖δ₂‖ / ‖z₂‖ (units) | 0.205 | 0.0937 |
| per-thought ‖δ‖ (t1…t6) | 7.63, 6.07, 10.6, 12.3, 12.6, 18.8 | 4.25, 2.79, 5.45, 5.85, 4.88, 9.3 |

Random spans that change the answer: 0.105. Code share of GCG δ by kind: E1 0.0827 (n 71); E2 0.092 (n 75). By span length: L=1 0.0901 (n 89); L=2 0.0848 (n 52); L=4 0.069 (n 5).

Same units as C1's minimal state attack (n 146): code share C1 0.385 vs GCG 0.0875; relative norm C1 0.222; cosine(C1 δ, GCG δ) 0.055.

## Descriptive (all; question-level means unless stated)

| quantity | GCG span | random spans |
|---|---|---|
| share in the value code | 0.0926 [0.0852, 0.1] | 0.0843 [0.0807, 0.0878] |
| share in gain-matched subspaces | 0.0208 | 0.0197 |
| share in a random 16-dim subspace | 0.0211 | 0.021 |
| excess over gain-matched | 0.0875 [0.0693, 0.11] (n 36) | 0.0711 [0.0618, 0.08] |
| ‖δ₂‖ / ‖z₂‖ (units) | 0.212 | 0.0981 |
| per-thought ‖δ‖ (t1…t6) | 8.17, 6.41, 11.1, 13.7, 14.7, 20.4 | 4.5, 2.96, 5.6, 6, 4.95, 9.08 |

Random spans that change the answer: 0.0935. Code share of GCG δ by kind: E1 0.0958 (n 115); E2 0.0924 (n 115). By span length: L=1 0.0965 (n 126); L=2 0.0871 (n 95); L=4 0.142 (n 8); L=12 0.0726 (n 1).

Same units as C1's minimal state attack (n 230): code share C1 0.382 vs GCG 0.0941; relative norm C1 0.228; cosine(C1 δ, GCG δ) 0.0611.
