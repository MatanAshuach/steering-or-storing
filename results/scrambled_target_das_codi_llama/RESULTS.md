# C44 Stage B — fidelity by design in CODI-GPT-2 and Llama-1B Coconut (results)

Pre-registered. Validity gates passed: codi **True**; llama **True**.

```
{
 "codi": {
  "orth_err_max": 3.5762786865234375e-07,
  "gm_questions": 60,
  "units": 257,
  "a0_size_ok": true,
  "a0_matches_full_derangement": true,
  "a0_no_same_answer": true,
  "a0_nested": true,
  "a25_size_ok": true,
  "a25_matches_full_derangement": true,
  "a25_no_same_answer": true,
  "a25_nested": true,
  "a50_size_ok": true,
  "a50_matches_full_derangement": true,
  "a50_no_same_answer": true,
  "a50_nested": true,
  "a75_size_ok": true,
  "a75_matches_full_derangement": true,
  "a75_no_same_answer": true,
  "a75_nested": true,
  "a100_size_ok": true,
  "a100_matches_full_derangement": true,
  "a100_no_same_answer": true,
  "a100_nested": true,
  "b0_size_ok": true,
  "b0_matches_full_derangement": true,
  "b0_no_same_answer": true,
  "b0_nested": true,
  "b25_size_ok": true,
  "b25_matches_full_derangement": true,
  "b25_no_same_answer": true,
  "b25_nested": true,
  "b50_size_ok": true,
  "b50_matches_full_derangement": true,
  "b50_no_same_answer": true,
  "b50_nested": true,
  "b75_size_ok": true,
  "b75_matches_full_derangement": true,
  "b75_no_same_answer": true,
  "b75_nested": true,
  "b100_size_ok": true,
  "b100_matches_full_derangement": true,
  "b100_no_same_answer": true,
  "b100_nested": true,
  "passed": true
 },
 "llama": {
  "orth_err_max": 3.5762786865234375e-07,
  "gm_questions": 60,
  "units": 192,
  "a0_size_ok": true,
  "a0_matches_full_derangement": true,
  "a0_no_same_answer": true,
  "a0_nested": true,
  "a25_size_ok": true,
  "a25_matches_full_derangement": true,
  "a25_no_same_answer": true,
  "a25_nested": true,
  "a50_size_ok": true,
  "a50_matches_full_derangement": true,
  "a50_no_same_answer": true,
  "a50_nested": true,
  "a75_size_ok": true,
  "a75_matches_full_derangement": true,
  "a75_no_same_answer": true,
  "a75_nested": true,
  "a100_size_ok": true,
  "a100_matches_full_derangement": true,
  "a100_no_same_answer": true,
  "a100_nested": true,
  "b0_size_ok": true,
  "b0_matches_full_derangement": true,
  "b0_no_same_answer": true,
  "b0_nested": true,
  "b25_size_ok": true,
  "b25_matches_full_derangement": true,
  "b25_no_same_answer": true,
  "b25_nested": true,
  "b50_size_ok": true,
  "b50_matches_full_derangement": true,
  "b50_no_same_answer": true,
  "b50_nested": true,
  "b75_size_ok": true,
  "b75_matches_full_derangement": true,
  "b75_no_same_answer": true,
  "b75_nested": true,
  "b100_size_ok": true,
  "b100_matches_full_derangement": true,
  "b100_no_same_answer": true,
  "b100_nested": true,
  "passed": true
 }
}
```

## Confirmatory (per-unit slope on measured IIA, question-level, Holm over the four)

| hypothesis | n (test/valid) | mean diff [95% CI] | mean test / valid | p (pooled) | p (Holm) | verdict |
|---|---|---|---|---|---|---|
| C44B-H1-codi: slope of excess-over-own-GM on IIA > 0 | 60 (44/16) | +0.0658 [+0.0156, +0.113] | +0.0658 / +0.0659 | 0.0098 | 0.02 | **STRONG** |
| C44B-H2-codi: slope of raw energy share on IIA > 0 | 257 (178/79) | +0.0825 [+0.0625, +0.102] | +0.0704 / +0.11 | 4.1e-14 | 1.2e-13 | **STRONG** |
| C44B-H1-llama: slope of excess-over-own-GM on IIA > 0 | 48 (35/13) | +0.0287 [-0.0746, +0.123] | +0.0329 / +0.0173 | 0.36 | 0.36 | **NOT SUPPORTED** |
| C44B-H2-llama: slope of raw energy share on IIA > 0 | 192 (134/58) | +0.153 [+0.119, +0.186] | +0.143 / +0.176 | 8.6e-15 | 3.4e-14 | **STRONG** |

## codi: per subspace (descriptive)

| series | p | subspace | dev IIA | mean energy share f | mean excess over own GM (n) | overlap with original code |
|---|---|---|---|---|---|---|
| a | 0.0 | a0 | 0.302 | 0.198 | 0.141 (60) | 0.842 |
| a | 0.25 | a25 | 0.249 | 0.202 | 0.142 (60) | 0.773 |
| a | 0.5 | a50 | 0.185 | 0.203 | 0.146 (60) | 0.692 |
| a | 0.75 | a75 | 0.109 | 0.189 | 0.135 (60) | 0.563 |
| a | 1.0 | a100 | 0.0642 | 0.177 | 0.122 (60) | 0.433 |
| b | 0.0 | b0 | 0.313 | 0.198 | 0.143 (60) | 0.843 |
| b | 0.25 | b25 | 0.253 | 0.2 | 0.145 (60) | 0.775 |
| b | 0.5 | b50 | 0.192 | 0.201 | 0.148 (60) | 0.67 |
| b | 0.75 | b75 | 0.106 | 0.191 | 0.137 (60) | 0.563 |
| b | 1.0 | b100 | 0.034 | 0.176 | 0.126 (60) | 0.403 |

Manipulation check (Spearman of IIA on p): series a -1; series b -1. IIA range 0.034–0.313. Fit over the 10 subspaces, mean excess = 0.127 + 0.0658 × IIA (descriptive).

## llama: per subspace (descriptive)

| series | p | subspace | dev IIA | mean energy share f | mean excess over own GM (n) | overlap with original code |
|---|---|---|---|---|---|---|
| a | 0.0 | a0 | 0.234 | 0.194 | 0.091 (44) | 0.868 |
| a | 0.25 | a25 | 0.213 | 0.195 | 0.0984 (38) | 0.811 |
| a | 0.5 | a50 | 0.196 | 0.195 | 0.0982 (42) | 0.745 |
| a | 0.75 | a75 | 0.123 | 0.184 | 0.101 (39) | 0.611 |
| a | 1.0 | a100 | 0.0553 | 0.164 | 0.086 (21) | 0.429 |
| b | 0.0 | b0 | 0.251 | 0.193 | 0.0915 (42) | 0.849 |
| b | 0.25 | b25 | 0.238 | 0.198 | 0.099 (43) | 0.821 |
| b | 0.5 | b50 | 0.174 | 0.194 | 0.0905 (43) | 0.748 |
| b | 0.75 | b75 | 0.115 | 0.185 | 0.101 (40) | 0.594 |
| b | 1.0 | b100 | 0.0468 | 0.166 | 0.0956 (33) | 0.456 |

Manipulation check (Spearman of IIA on p): series a -1; series b -1. IIA range 0.0468–0.251. Fit over the 10 subspaces, mean excess = 0.0943 + 0.00574 × IIA (descriptive).

Every code keeps its last epoch (Amendment 1). Stage A (GPT-2 Coconut) is in `results/scrambled_target_das/`.

