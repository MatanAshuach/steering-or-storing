# Experiment 14: GSM8K counterfactual number edits (results)

Pre-registered. Δ_t = difference-in-differences of logit-lens log-probs (new − old value), edited vs original. Thoughts 1–6.

## test: 867 edits on 590 questions

### Hypotheses (primary set: all decodable edits)

| hypothesis | n | median | one-sided p | Holm p |
|---|---|---|---|---|
| H25 | 454 | +12.348 | 4.7e-71 | — |
| H26 | 372 | +10.445 | 5e-54 | — |
| H27 | 372 | +9.507 | 7.3e-42 | 7.3e-42 |
| H27b | 372 | +9.750 | 2.1e-51 | 4.2e-51 |
| H28 | 277 | +0.574 | 2.5e-38 | — |

Robustness (questions correct at k6 before the edit):

| hypothesis | n | median | one-sided p | Holm p |
|---|---|---|---|---|
| H25 | 175 | +15.832 | 9.5e-31 | — |
| H26 | 148 | +15.991 | 2.5e-25 | — |
| H27 | 148 | +15.596 | 3.8e-23 | — |
| H27b | 148 | +15.430 | 5.3e-25 | — |
| H28 | 109 | +0.688 | 2.7e-18 | — |

### Mean Δ_t profiles (thoughts 1–6)

| edit | value | n | t1 | t2 | t3 | t4 | t5 | t6 |
|---|---|---|---|---|---|---|---|---|
| E1 | v1 | 454 | +1.54 | +11.05 | +0.99 | +0.51 | +2.20 | +1.53 |
| E1 | v2 | 304 | +0.67 | +2.37 | +0.60 | +0.43 | +10.50 | +0.72 |
| E1 | ans | 408 | +0.50 | +1.83 | +0.36 | +0.20 | +6.11 | +0.50 |
| E2 | v2 | 372 | +0.31 | +1.17 | +0.47 | +1.30 | +10.07 | +0.92 |
| E2 | ans | 342 | +0.19 | +0.92 | +0.31 | +0.47 | +6.36 | +0.59 |

### Mean relative L2 distance D_t (edited vs original thought)

| edit | n | t1 | t2 | t3 | t4 | t5 | t6 |
|---|---|---|---|---|---|---|---|
| E1 | 473 | 0.226 | 0.713 | 0.470 | 0.174 | 0.609 | 0.284 |
| E2 | 394 | 0.097 | 0.248 | 0.218 | 0.280 | 0.708 | 0.318 |

### Specificity: Δ(new value) − mean Δ(decoys new±1, ±2) at the target thought

| test | n | median | one-sided p |
|---|---|---|---|
| E1, v1, thought 2 | 436 | +4.009 | 1.5e-63 |
| E2, v2, thought 5 | 362 | +3.400 | 2.9e-46 |

### Behaviour

| edit / subset | n | k6 answer = new gold | k6 answer = old gold | k0 answer = new gold |
|---|---|---|---|---|
| E1/all | 473 | 33.0% | 1.7% | 5.1% |
| E1/orig_k6_correct | 178 | 74.2% | 2.2% | 10.1% |
| E2/all | 394 | 34.0% | 2.0% | 5.3% |
| E2/orig_k6_correct | 153 | 75.2% | 3.9% | 8.5% |

### Exploratory: LD vs LI (two-sided Mann–Whitney)

| measure | LD n | LD median | LI n | LI median | p |
|---|---|---|---|---|---|
| E1 Δ_2(v1) | 150 | +15.879 | 25 | +14.372 | 0.39 |
| E2 Δ_5(v2) | 125 | +15.191 | 23 | +18.495 | 0.0079 |
| E2 Δ_2(v2) | 125 | +0.097 | 23 | +0.581 | 0.0064 |

## valid: 337 edits on 226 questions

### Hypotheses (primary set: all decodable edits)

| hypothesis | n | median | one-sided p | Holm p |
|---|---|---|---|---|
| H25 | 173 | +9.568 | 2.7e-25 | — |
| H26 | 150 | +5.903 | 2e-20 | — |
| H27 | 150 | +5.610 | 7.7e-14 | 7.7e-14 |
| H27b | 150 | +5.834 | 1.6e-18 | 3.3e-18 |
| H28 | 111 | +0.513 | 6e-09 | — |

Robustness (questions correct at k6 before the edit):

| hypothesis | n | median | one-sided p | Holm p |
|---|---|---|---|---|
| H25 | 85 | +14.428 | 1.5e-15 | — |
| H26 | 65 | +15.585 | 9.4e-12 | — |
| H27 | 65 | +15.033 | 2.7e-11 | — |
| H27b | 65 | +15.726 | 1.3e-11 | — |
| H28 | 51 | +0.701 | 8.5e-08 | — |

### Mean Δ_t profiles (thoughts 1–6)

| edit | value | n | t1 | t2 | t3 | t4 | t5 | t6 |
|---|---|---|---|---|---|---|---|---|
| E1 | v1 | 173 | +1.26 | +9.07 | +0.74 | +0.65 | +2.81 | +1.25 |
| E1 | v2 | 133 | +0.38 | +2.36 | +0.54 | +0.50 | +9.71 | +0.57 |
| E1 | ans | 161 | +0.12 | +1.61 | +0.30 | +0.37 | +6.59 | +0.56 |
| E2 | v2 | 150 | +0.34 | +1.13 | +0.47 | +0.94 | +8.92 | +1.05 |
| E2 | ans | 141 | +0.19 | +0.57 | +0.30 | +0.32 | +6.28 | +0.64 |

### Mean relative L2 distance D_t (edited vs original thought)

| edit | n | t1 | t2 | t3 | t4 | t5 | t6 |
|---|---|---|---|---|---|---|---|
| E1 | 180 | 0.208 | 0.626 | 0.418 | 0.183 | 0.611 | 0.279 |
| E2 | 157 | 0.124 | 0.331 | 0.279 | 0.287 | 0.684 | 0.322 |

### Specificity: Δ(new value) − mean Δ(decoys new±1, ±2) at the target thought

| test | n | median | one-sided p |
|---|---|---|---|
| E1, v1, thought 2 | 167 | +2.939 | 4.5e-21 |
| E2, v2, thought 5 | 148 | +3.305 | 4.6e-17 |

### Behaviour

| edit / subset | n | k6 answer = new gold | k6 answer = old gold | k0 answer = new gold |
|---|---|---|---|---|
| E1/all | 180 | 41.1% | 2.8% | 6.7% |
| E1/orig_k6_correct | 85 | 77.6% | 3.5% | 10.6% |
| E2/all | 157 | 38.2% | 1.9% | 8.9% |
| E2/orig_k6_correct | 65 | 78.5% | 3.1% | 15.4% |

### Exploratory: LD vs LI (two-sided Mann–Whitney)

| measure | LD n | LD median | LI n | LI median | p |
|---|---|---|---|---|---|
| E1 Δ_2(v1) | 76 | +15.268 | 9 | +12.563 | 0.73 |
| E2 Δ_5(v2) | 59 | +16.792 | 6 | +11.760 | 0.17 |
| E2 Δ_2(v2) | 59 | +0.145 | 6 | +0.360 | 0.29 |

## Verdicts (test p < 0.05 [Holm for H27/H27b] AND valid one-sided p < 0.05)

- **H25: SUPPORTED** (test p = 4.7e-71, valid p = 2.7e-25)
- **H26: SUPPORTED** (test p = 5e-54, valid p = 2e-20)
- **H27: SUPPORTED** (test p = 7.3e-42, valid p = 7.7e-14)
- **H27b: SUPPORTED** (test p = 4.2e-51, valid p = 1.6e-18)
- **H28: SUPPORTED** (test p = 2.5e-38, valid p = 6e-09)
