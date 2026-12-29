# C53 Part B — why gate G2 failed (written after RESULTS.md, descriptive only)

G2 (matched route at k = 20 reproduces C34X's stored ε̂ on ≥ 90% of questions) passed for DAS (42/42) but not for the
rebuilt matched control (34/42 = 0.81). G1 passed at 0.905 (38/42; the four misses differ in err_max by 0.02–0.03).
The 8 non-reproduced questions differ by exactly one grid step, in both directions: 5 easier now (1.13→0.8 ×2,
0.8→0.57, beyond-grid→1.6 ×2), 3 harder (1.6→beyond grid ×3). None crosses ε = 0.4, so Figure 4's Llama success at
0.4 (DAS 43%, matched 19%) is reproduced exactly. Likely cause: the matched control is rebuilt on the GPU from a
finite-difference spectrum; small arithmetic differences change the basis slightly. Part B is
reported as a self-consistent comparison (both routes searched in this run): gap unchanged from 20 to 120 steps
(R = 1.015 [0.969, 1.076]; matched cheaper / dearer 0 / 33 at k = 60 and 120; 1 / 33 at k = 20, the one exception being
test-1018, a tie in the stored data).
