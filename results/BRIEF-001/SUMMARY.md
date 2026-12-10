# BRIEF-001 — HET vs CTRL: results summary

**Outcome: no pre-registered primary outcome reached the official Bonferroni threshold (alpha = 0.0167).**
This is a null result with n = 10 seed pairs. It is not evidence that the conditions do not differ.

## How the runs were made
- 20 runs: seeds 1..10 x {HET, CTRL}, 2400 simulated s each, fixed step 1/120 s, code at commit `1686799` (clean tree).
- Run on a **Linux cloud machine** (Claude Code cloud session), not on the user's Windows PC:
  Python 3.13.18, pymunk 7.4.0, numpy 2.5.3, pandas 3.0.5 (exact values are in each `metadata.json`).
  Floating-point results may differ from a run on Windows / Python 3.14 / pymunk 7.3.1, so the same seed
  on the user's PC need not reproduce these exact CSVs.
- 4 runner processes in parallel (`--conditions` x `--seeds` subsets of the unchanged runner). Each run is
  an independent process state, so parallelism does not change results.
- All 20 runs `complete`; 0 extinctions; 0 numerical-error (NaN/inf) deaths.
- Analysis change made **before** any result existed: the plain-language statements now use the
  Bonferroni threshold 0.05/3 as the official criterion (user decision). Raw p-values are shown unchanged.

## Primary outcomes (last 20% of each run, seed = unit)
| outcome | HET mean | CTRL mean | test | raw p | Cliff's delta (95% paired bootstrap CI) | official |
|---|---|---|---|---|---|---|
| Mean limb count | 1.12 | 1.51 | sign-flip permutation | 0.348 | -0.30 (-0.84 .. 0.40) | not significant |
| Single-segment share | 0.41 | 0.12 | sign-flip permutation | 0.049 | 0.80 (0.40 .. 1.00) | not significant (p > 0.0167) |
| Class-share vector | see below | | Euclidean distance of mean share vectors, exact paired permutation (one pre-defined test) | 0.065 | n/a | not significant |

Mean class shares, HET: limbs 0.03, size 0.15, reach 0.07, agility 0.11, power 0.18, generalist 0.46.
Mean class shares, CTRL: limbs 0.01, size 0.06, reach 0.17, agility 0.26, power 0.30, generalist 0.20.

## Honest notes
- The single-segment share leans toward HET (9 of 10 seed pairs higher in HET; large effect size), but it does
  not pass the pre-registered corrected threshold. Treat it as a hypothesis for a replication, not a finding.
- Two CTRL runs (seeds 4 and 10) sat at small populations (~20) in the window instead of the cap (120), so
  their shares come from few creatures. CTRL seed 4 alone is 75% single-segment. HET seed 7 became ~100% single-segment.
- In HET the population piles into Pond (TL, ~77 of 120) and almost leaves Ice (BR, ~3) — exploratory only.
- n = 10 per condition gives low power; the smallest possible exact p with 10 pairs is 0.002.
- One drag model only (quadratic drag off, the default on main). One mean-matched control only.

Full report: [analysis/results.md](analysis/results.md). Plots: `analysis/*.png`. Raw per-run data: `<COND>_seedNN/`.
