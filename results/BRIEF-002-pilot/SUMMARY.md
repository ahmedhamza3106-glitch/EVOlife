# BRIEF-002 Step A - pilot (descriptive only)

**This is a pilot to choose parameters, not a result.** 3 seeds per condition, 1200 simulated s,
no statistical tests. Run 2026-12-09 in a Linux cloud sandbox (Python 3.13, pymunk 7.x, headless),
not on the user's Windows / Python 3.14 setup.

## Conditions
| run | world |
|---|---|
| BASE | `default_world()` (unchanged) |
| DEP_k3 / DEP_k10 | `with_depletion(default_world(), k)`: food density x k and regrowth time x k in every biome |
| DEP_PATCH_k3 / DEP_PATCH_k10 | DEP + 3 drifting fertile patches per biome: radius 150 px, speed 5 px/s, contrast 5 (regrowth 5x faster inside than outside, re-normalised), turn_sigma 0.5 rad/sqrt(s) |

Patch parameters are **pilot choices** made before seeing any data; they were not tuned.
Energy supply rate per biome equals BASE in every run (nominal check in each metadata.json: 0.0% difference;
measured "saturated supply" in `src/test_brief002.py`: within 1%).

## Last 20% of each run (960-1200 s), mean of 3 seeds
| run | single-segment share | mean path length (px) | mean net displacement (px) | mean limbs | population | extinctions |
|---|---|---|---|---|---|---|
| BASE | 0.31 (0.16 / 0.36 / 0.43) | 1144 | 67 | 1.28 | 120 (cap) | 0 |
| DEP_k3 | 0.19 (0.12 / 0.17 / 0.29) | 2132 | 117 | 1.60 | 120 | 0 |
| DEP_k10 | 0.03 (0.02 / 0.04 / 0.02) | 2626 | 167 | 1.61 | 120 | 0 |
| DEP_PATCH_k3 | 0.22 (0.11 / 0.35 / 0.20) | 1534 | 119 | 1.38 | 120 | 0 |
| DEP_PATCH_k10 | 0.13 (0.08 / 0.30 / 0.02) | 1996 | 148 | 1.75 | 120 | 0 |

Per-seed numbers: `pilot_runs.csv`. Over time: `single_segment_share.png`, `mean_path_length.png`, `population.png`.
Visuals (seed 1, same run as the table): `strip_k10_seed01.png`, `strip_k3_seed01.png` (t = 5, 150, 600 s),
`zoom_meadow_k10_seed01.gif` (Meadow biome, t = 600-720 s).

## What it suggests (to be tested in Step B, not claimed)
- Local depletion lowered the single-segment share in all 3 paired seeds at k = 10, and in 2 of 3 at k = 3.
  No condition went extinct; all sat at the population cap (120) at the end.
- Drifting patches did not add anything visible on top of DEP; at k = 10 they looked weaker than DEP alone
  (driven by seed 2). One untested explanation: creatures are blind, so a patch helps whoever it happens to
  pass over, including sitters.
- Path length is higher under DEP, but part of that may come from body plan (more limbs), not only from
  "moving to food". Net displacement points the same way.

## Caveats
- 3 seeds, 1200 s instead of 2400 s. Seeds 1-3 are also in Step B's planned seed set 1..10.
- k = 10 starts with 10x standing stock at t = 0 (one-time windfall; supply rate is unchanged).
- Runs used commits 8ce1cc4 / 3a701f0 / 848f91a; the simulation code is identical in all three
  (later commits only touched tests, viewer, and the summary script).
