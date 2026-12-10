# BRIEF-002: Make movement pay through the environment (local depletion + drifting fertile patches)
Status: done (Step B: BASE vs DEP k=10, seeds 11-20; results in results/BRIEF-002/results.md)

## Goal & Hypothesis
Context: BRIEF-001 (PR 3) found no significant difference after Bonferroni, but a strong hint: single-segment (stationary) bodies were ~41% in HET vs ~12% in CTRL (p=0.049, Cliff's delta 0.80). Likely cause: food regrows fast, so sitting still is enough; the rich Pond acts as a refuge.
Goal: make moving more profitable than sitting still while movement stays costly, using ONLY the environment (no fitness, no penalty, no movement reward).
Principle: a sitter only eats what regrows within its reach; a mover eats the stock accumulated along its path. Movement pays when local regrowth is slow relative to standing stock.
H1: slower local regrowth (DEP) and drifting fertile patches (DEP+PATCH) reduce the share of single-segment bodies and increase path length vs BASE. H0 is a valid outcome.
Statistical unit = seed.

## Core Logic / Parameters / Rules
Hard constraint: TOTAL ENERGY SUPPLY RATE per biome stays equal to BASE (supply = food density x energy per item / regrowth time). We change how food is distributed in space and time, not how much there is. Document the calculation in run metadata.
Tool 1, local depletion (DEP): multiply each biome's regrowth time by k AND food item density by k (supply constant). Larger standing stock, slower local renewal. New config field, default k=1 (behaviour unchanged).
Tool 3, drifting fertile patches (PATCH): each biome has N_patches (start 3) circular fertility zones of radius R that drift slowly (random smooth heading, bounces off biome edges, speed v_patch). Regrowth inside a patch is faster and outside slower, scaled so the biome's total supply stays equal to BASE. Patch motion uses its own seeded RNG stream (SeedSequence spawn); same seed = same patch paths. Defaults off (behaviour unchanged). Patches should be visible in the viewer (faint overlay) so the user can watch them.
Creature-side: NO change. Movement cost (actuation cost, drag) unchanged. mass^0.75 is NOT part of this brief.
Step A, pilot (before the main experiment): 3 seeds, DEP with k in {3, 10}, and DEP+PATCH with the chosen k; shorter runs allowed. Pick k and patch parameters (N, R, v_patch) that do not cause extinction. Show the user before/after visuals (GIF or screenshots) and get his approval of the chosen values before Step B. Record that these values were tuned in a pilot.
Step B, main experiment: conditions BASE, DEP, DEP+PATCH; 10 seeds each (seeds 1..10, paired founders across conditions as in BRIEF-001); 2400 simulated s; same runner/logging as BRIEF-001.
Primary outcome (one, fixed now): share of single-segment bodies over the last 20% of the run. Planned comparisons: DEP vs BASE and DEP+PATCH vs BASE, Bonferroni over these 2 (alpha 0.025), paired test + Cliff's delta with paired bootstrap CI, raw p also reported.
Secondary (exploratory, labelled so): mean path length per creature, mean limb count, class shares, population size, per-biome population.

## Expected Behavior & Edge Cases
- With k=1 and patches off, results must be bit-identical to the current code (regression test).
- Supply check: measured energy supply rate per biome within ~1% of BASE in every condition.
- Very high k may cause population crashes (long initial ramp-up); log extinction as an outcome, never exclude.
- Patches must stay inside their biome; patch overlap allowed.
- Blind movement: creatures have no senses, so movement only helps via random encounter with accumulated food. Do not add sensing in this brief.
- If DEP alone already removes the single-segment advantage, report it; PATCH is then judged by secondary outcomes.

## Planner notes (Step A)
- Implemented: `engine.with_depletion(world, k)`, `engine.PatchConfig` (in `WorldConfig.patches`, `n_patches = 0` = off),
  `engine.supply_rates`, `Engine.supply_rate_now`; viewer overlay + `--k/--patches` options in `src/main.py`;
  `tools/brief002_runner.py`, `tools/brief002_pilot_summary.py`, `tools/brief002_visuals.py`; tests in `src/test_brief002.py`
  (golden-hash regression = default behaviour bit-identical; nominal and measured supply within 1%).
- Patch regrowth: an eaten item regrows at speed m_in inside a patch and m_out outside, re-normalised every 1/30 s per
  biome so that the sum of speeds equals the item count (supply exactly equal to BASE).
- Pilot (3 seeds, 1200 s): see `results/BRIEF-002-pilot/SUMMARY.md`. k and patch values are pilot choices.

## Step B scope (approved by the user 2026-12-09, fixed BEFORE any Step B data)
- Conditions: BASE vs DEP with k = 10 only. DEP_PATCH is dropped from Step B (pilot showed no added effect; patches become future work).
- Seeds 11..20 (fresh; seeds 1-3 were used to choose k in the pilot), paired founders across conditions, 2400 simulated s.
- Primary outcome unchanged: single-segment share over the last 20% of the run. One planned comparison (DEP vs BASE):
  exact paired sign-flip test, alpha 0.05 (also reported against the original 0.025), Cliff's delta with paired bootstrap CI, raw p.
- Secondary (exploratory): mean path length, mean net displacement, mean limb count, class shares, population, per-biome population.
- Step B result: single-segment share BASE 0.318 vs DEP 0.016, DEP lower in 10/10 pairs, exact sign-flip p = 0.002,
  Cliff's delta -0.86 [-1.00, -0.64]. Mechanism (movement vs limb sweep in dense food) not separated. See results/BRIEF-002/.
