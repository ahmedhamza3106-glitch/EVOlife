# BRIEF-002 Step B - results (BASE vs DEP k=10)

Seeds 11-20, 2400 simulated s, paired founders. Unit = seed. Window = last 20% of each run.

## Primary: single-segment share (DEP vs BASE)
- n pairs: 10 (missing: none)
- mean BASE 0.318, mean DEP 0.016, mean paired difference -0.302, median -0.338
- DEP lower in 10 of 10 pairs
- exact paired sign-flip p = 0.0020 (alpha 0.05; original plan 0.025): significant at 0.05, significant at 0.025
- Cliff's delta (DEP vs BASE) -0.860, 95% paired bootstrap CI [-1.000, -0.640]

## Secondary (exploratory, no significance claim)
| outcome | BASE | DEP | DEP lower / higher (pairs) | p (sign-flip) | Cliff's delta |
|---|---|---|---|---|---|
| Mean path length of living creatures (px) | 1728.799 | 3115.593 | 2 / 8 | 0.0273 | 0.720 |
| Mean net displacement of living creatures (px) | 80.981 | 150.818 | 2 / 8 | 0.0117 | 0.680 |
| Mean limb count | 1.183 | 2.210 | 1 / 9 | 0.0039 | 0.860 |
| Population | 119.993 | 120.000 | 0 / 1 | 1.0000 | 0.100 |
| Class share: limbs | 0.025 | 0.112 | 2 / 6 | 0.1797 | 0.280 |
| Class share: size | 0.210 | 0.188 | 3 / 6 | 0.7891 | 0.130 |
| Class share: reach | 0.190 | 0.138 | 6 / 4 | 0.3379 | -0.300 |
| Class share: agility | 0.099 | 0.096 | 5 / 5 | 0.9121 | 0.050 |
| Class share: power | 0.189 | 0.232 | 3 / 7 | 0.6484 | 0.180 |
| Class share: generalist | 0.286 | 0.234 | 6 / 4 | 0.4102 | -0.140 |

Extinctions: BASE 0, DEP 0.

## How to read this (honest limits)
- One planned comparison, values (k = 10) chosen in a 3-seed pilot on DIFFERENT seeds (1-3) and frozen before Step B.
  Scope change (DEP_PATCH dropped, fresh seeds 11-20) was written into the brief before any Step B data existed.
- What is shown: in a world where food is denser but grows back more slowly in each spot (same total supply),
  single-segment bodies almost disappear (0.32 -> 0.02, 10/10 seeds). No fitness function or movement reward was added.
- What is NOT shown: WHY. Two explanations fit and are not separated here: (a) moving to reach the standing stock
  pays; (b) with 10x denser food, a body with more limbs sweeps over more items even without travelling.
  Net displacement roughly doubled (exploratory), which supports (a) but does not rule out (b).
- k = 10 also gives a 10x standing stock at t = 0 (one-time windfall). The difference lasts to 2400 s, long after the
  slowest biome's regrowth time (600 s), so it is not only a start-up effect, but the windfall is not controlled for.
- All runs sat at the population cap (120) most of the time; cap effects are not studied. No extinctions, no NaN deaths.
- Linux cloud sandbox, Python 3.13, headless. Runs used commits 2f06539 / 4b38d4d (simulation code identical; only the
  brief and this analysis script differ). Not reproduced on Windows / Python 3.14.
- Visuals in `results/BRIEF-002-pilot/` are from the pilot (seed 1), same BASE and DEP k = 10 worlds.
