# Experiment 22: learned subspace interventions (DAS) on the GSM8K thoughts (results)

Pre-registered. Trained on GSM8k-Aug train pairs only; evaluated on first-step edits answered correctly before and after the edit. IIA = interchange accuracy (answer = the edited question's gold).

## Training (dev selection)

| config | selected epoch | dev IIA | n train / dev |
|---|---|---|---|
| das_t2_r4 | 4 | 14.9% | 2178 / 241 |
| das_t2_r64 | 4 | 83.0% | 2178 / 241 |
| das_t2_r16 | 3 | 81.7% | 2178 / 241 |
| das_t1_r16 | 4 | 10.0% | 2178 / 241 |
| das_t3_r16 | 1 | 0.0% | 2178 / 241 |
| das_t2_r1 | 1 | 0.4% | 2178 / 241 |

## test: 132 units

Sanity: S1 excluded 0; S1/S2 units 30; S4 asserted at training.

| hypothesis | n | rate | vs | discordant (+/−) | one-sided p |
|---|---|---|---|---|---|
| H130: IIA das_t2_r4 > rand_t2_r4 | 132 | 13.6% | 0.0% | 18/0 | 3.8e-06 |
| H131: IIA das_t2_r16 > das_t3_r16 | 132 | 80.3% | 0.0% | 106/0 | 1.2e-32 |
| H133: lens Δ at thought 2 > 0 on das_t2_r4 flips | 18 | median +9.26 nats | — | — | 3.8e-06 |

| intervention | IIA / broken (n) |
|---|---|
| das_t2_r1 | 0.0% / 7.6% (132) |
| das_t2_r4 | 13.6% / 18.9% (132) |
| das_t2_r16 | 80.3% / 10.6% (132) |
| das_t2_r64 | 87.1% / 9.1% (132) |
| full_t2 | 88.6% / 6.8% (132) |
| rand_t2_r1 | 0.0% / 0.0% (132) |
| rand_t2_r4 | 0.0% / 0.0% (132) |
| rand_t2_r16 | 0.0% / 0.8% (132) |
| rand_t2_r64 | 0.0% / 1.5% (132) |
| das_t3_r16 | 0.0% / 0.0% (132) |
| rand_t3_r16 | 0.0% / 0.0% (132) |
| das_t1_r16 | 6.1% / 3.8% (132) |

Lens visibility (median Δ of [logP(new) − logP(old)] vs the clean run, nats):

| intervention | thought 2 (step-1 value) | thought 5 (step-2 value) |
|---|---|---|
| das_t2_r1 | +0.54 (n=129) | +0.05 (n=130) |
| das_t2_r4 | +4.59 (n=129) | +1.69 (n=130) |
| das_t2_r16 | +11.71 (n=129) | +15.07 (n=130) |
| das_t2_r64 | +12.32 (n=129) | +15.47 (n=130) |
| full_t2 | +16.43 (n=129) | +16.39 (n=130) |

Alignment of learned rows with the top-200 number-unembedding directions (random = 0.260): das_t2_r1: 0.707, das_t2_r4: 0.772, das_t2_r16: 0.715, das_t2_r64: 0.406, das_t3_r16: 0.252, das_t1_r16: 0.489

## valid: 66 units

Sanity: S1 excluded 0; S1/S2 units 30; S4 asserted at training.

| hypothesis | n | rate | vs | discordant (+/−) | one-sided p |
|---|---|---|---|---|---|
| H130: IIA das_t2_r4 > rand_t2_r4 | 66 | 22.7% | 0.0% | 15/0 | 3.1e-05 |
| H131: IIA das_t2_r16 > das_t3_r16 | 66 | 69.7% | 0.0% | 46/0 | 1.4e-14 |
| H133: lens Δ at thought 2 > 0 on das_t2_r4 flips | 15 | median +6.85 nats | — | — | 3.1e-05 |

| intervention | IIA / broken (n) |
|---|---|
| das_t2_r1 | 1.5% / 4.5% (66) |
| das_t2_r4 | 22.7% / 16.7% (66) |
| das_t2_r16 | 69.7% / 18.2% (66) |
| das_t2_r64 | 72.7% / 15.2% (66) |
| full_t2 | 83.3% / 9.1% (66) |
| rand_t2_r1 | 0.0% / 0.0% (66) |
| rand_t2_r4 | 0.0% / 0.0% (66) |
| rand_t2_r16 | 0.0% / 1.5% (66) |
| rand_t2_r64 | 0.0% / 1.5% (66) |
| das_t3_r16 | 0.0% / 0.0% (66) |
| rand_t3_r16 | 0.0% / 0.0% (66) |
| das_t1_r16 | 7.6% / 7.6% (66) |

Lens visibility (median Δ of [logP(new) − logP(old)] vs the clean run, nats):

| intervention | thought 2 (step-1 value) | thought 5 (step-2 value) |
|---|---|---|
| das_t2_r1 | +0.59 (n=66) | +0.10 (n=64) |
| das_t2_r4 | +4.80 (n=66) | +3.15 (n=64) |
| das_t2_r16 | +10.91 (n=66) | +12.81 (n=64) |
| das_t2_r64 | +12.55 (n=66) | +12.93 (n=64) |
| full_t2 | +15.38 (n=66) | +13.69 (n=64) |

Alignment of learned rows with the top-200 number-unembedding directions (random = 0.260): das_t2_r1: 0.707, das_t2_r4: 0.772, das_t2_r16: 0.715, das_t2_r64: 0.406, das_t3_r16: 0.252, das_t1_r16: 0.489

## Verdicts (test p < 0.05 AND valid p < 0.05)

- **H130: SUPPORTED** (test p = 3.8e-06, valid p = 3.1e-05)
- **H131: SUPPORTED** (test p = 1.2e-32, valid p = 1.4e-14)
- **H133: SUPPORTED** (test p = 3.8e-06, valid p = 3.1e-05)
