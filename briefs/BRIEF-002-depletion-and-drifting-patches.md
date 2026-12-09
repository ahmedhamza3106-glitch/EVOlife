# BRIEF-002: Make movement pay through the environment (local depletion + drifting fertile patches)
Status: draft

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
