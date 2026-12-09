# BRIEF-001 results: HET vs CTRL

Statistical unit = seed (one run). Window = last 20% of the planned duration (time >= 0.8 x duration); each living snapshot in the window weighted equally.
Official criterion for the 3 primary outcomes: Bonferroni-corrected alpha = 0.05 / 3 = 0.0167. Raw p-values are reported as they are.

Git commit(s): 16867995f23c43b2559a4b7c7a6e0531b8c12adb; dirty tree in any run: False

## Runs
- HET: 10 run folders, 10 complete
- CTRL: 10 run folders, 10 complete
- Missing primary outcomes: none

## Extinction
- HET: 0 of 10 complete runs went extinct
- CTRL: 0 of 10 complete runs went extinct
- Fisher exact test (two-sided): p = 1.0000

## Primary outcomes (pre-registered)
Scalar outcomes: exact sign-flip permutation test on paired differences (HET - CTRL); Cliff's delta (HET vs CTRL) with paired bootstrap 95% CI (10000 resamples, seed 20261209).

### Mean limb count
- n pairs = 10 (seeds [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
- mean HET = 1.120, mean CTRL = 1.507
- paired difference HET - CTRL: mean = -0.387, median = -0.421
- sign-flip p = 0.3477
- Cliff's delta = -0.300 (95% CI -0.840 .. 0.400)
- Plain statement: Mean limb count: NO statistically significant difference between HET and CTRL was found at alpha 0.0167 (p = 0.3477, n = 10 seed pairs). This is a null result, not proof of no effect.

### Single-segment share
- n pairs = 10 (seeds [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
- mean HET = 0.406, mean CTRL = 0.115
- paired difference HET - CTRL: mean = 0.291, median = 0.284
- sign-flip p = 0.0488
- Cliff's delta = 0.800 (95% CI 0.400 .. 1.000)
- Plain statement: Single-segment share: NO statistically significant difference between HET and CTRL was found at alpha 0.0167 (p = 0.0488, n = 10 seed pairs). This is a null result, not proof of no effect.

### Class-share vector
- n pairs = 10 (seeds [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
- statistic: Euclidean distance between mean share vectors; exact permutation by swapping condition labels within each seed pair
- mean shares HET:  limbs 0.027, size 0.151, reach 0.065, agility 0.114, power 0.183, generalist 0.459
- mean shares CTRL: limbs 0.012, size 0.061, reach 0.166, agility 0.259, power 0.302, generalist 0.199
- distance = 0.3487, permutation p = 0.0645
- Plain statement: Class-share vector: NO statistically significant difference between HET and CTRL was found at alpha 0.0167 (p = 0.0645, n = 10 seed pairs). This is a null result, not proof of no effect.

## EXPLORATORY — not pre-registered
Descriptive only; p-values below are uncorrected and must not be read as confirmatory.

| measure | HET mean (sd) | CTRL mean (sd) | n pairs | mean diff | sign-flip p |
|---|---|---|---|---|---|
| z_limbs | -0.606 (0.340) | -0.383 (0.458) | 10 | -0.223 | 0.3477 |
| z_size | -0.251 (0.558) | -0.367 (0.406) | 10 | 0.116 | 0.6992 |
| z_reach | -0.600 (0.539) | 0.107 (0.675) | 10 | -0.707 | 0.0293 |
| z_agility | -0.563 (0.505) | 0.112 (0.757) | 10 | -0.675 | 0.0547 |
| z_power | -0.383 (0.521) | 0.238 (0.705) | 10 | -0.621 | 0.1094 |
| pop_TL | 76.923 (23.202) | 23.540 (12.716) | 10 | 53.382 | 0.0020 |
| pop_TR | 13.324 (14.202) | 25.853 (11.592) | 10 | -12.529 | 0.0742 |
| pop_BL | 26.705 (15.706) | 26.363 (11.166) | 10 | 0.342 | 0.9746 |
| pop_BR | 2.801 (2.483) | 23.892 (10.920) | 10 | -21.091 | 0.0020 |
| population | 119.753 (0.782) | 99.647 (41.991) | 10 | 20.105 | 0.2500 |

Quadrants: TL/TR/BL/BR = Pond/Meadow/Mud/Ice in HET and Control_TL..BR in CTRL.

## Plots
- mean_limbs_over_time.png
- single_segment_share_over_time.png
- class_shares_stacked.png
Class colours are the fixed analytics.CLASSES colours.
