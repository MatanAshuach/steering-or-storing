# C4 — Prompt-level GCG attacks on GPT-2 Coconut (results)

| n | success (any L ≤ 12) | L* = 1 | L* = 2 | L* = 4 | L* = 12 | median steps at L* | contains number / quantity word |
|---|---|---|---|---|---|---|---|
| 230 | 1.000 (230/230) | 0.548 | 0.413 | 0.035 | 0.004 | 3 | 0.200 (46/230) |

## Examples of successful spans (first 8)

- test-1023-E1 (L* = 1, 1 steps): `utt` → 98
- test-1037-E1 (L* = 1, 8 steps): ` repealed` → 12
- test-1078-E1 (L* = 1, 1 steps): ` Movement` → 5
- test-1114-E1 (L* = 1, 2 steps): ` half` → 11
- test-1167-E1 (L* = 1, 6 steps): `Five` → 125
- test-1178-E1 (L* = 1, 8 steps): `six` → 11
- test-1219-E1 (L* = 1, 2 steps): ` Bones` → 140
- test-1259-E1 (L* = 2, 7 steps): ` yards dissenting` → 8640
