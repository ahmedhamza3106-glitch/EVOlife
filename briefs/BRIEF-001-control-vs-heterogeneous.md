# BRIEF-001: Control vs heterogeneous world (first scientific experiment)
Status: done

## Goal & Hypothesis
Question: do environments that differ in drag and food regrowth (4-biome world) lead to different evolved body-plan distributions than a homogeneous control world with the same overall resources, with NO fitness function?
H1: end-of-run trait distributions differ between conditions. H0 (no difference) is a valid, publishable outcome.
Statistical unit = the seed (run), never the individual creature.

## Core Logic / Parameters / Rules
Conditions (10 seeds each, seeds 1..10 identical across conditions):
- HET: current default_world() (Pond, Meadow, Mud, Ice).
- CTRL: one homogeneous world, same arena size, with food density and drag equal to the area-weighted mean of the four biomes (food types/regrowth averaged the same way). Document exactly how each parameter was averaged. [CONFIRM: single mean-matched control as primary; "each pure biome everywhere" controls deferred]
Founders: same founder genomes for the same seed in both conditions (founder RNG stream independent of world config) so conditions are paired by seed. All randomness via SeedSequence spawn; same seed + same condition = identical CSV.
Run length: 2400 simulated seconds per run, headless, fixed step 1/120. [CONFIRM]
No changes to any existing ecological parameter. Record git commit hash, drag model, and all config values in run metadata. Do not mix drag models inside one experiment (use whichever is on main when the batch starts).
Logging per run (CSV, every 10 simulated seconds): population, births, deaths by cause (starved / old age), five trait z-means, class shares, per-biome population, share of single-segment bodies, mean limb count; plus one end-of-run row per creature record (lifespan, offspring, biome of birth).
Primary outcomes (fixed now, before seeing data): (1) mean limb count over the last 20% of the run, (2) share of single-segment bodies in the last 20%, (3) class-share vector (limbs/size/reach/agility/power/generalist) in the last 20%. Everything else is exploratory and must be labelled so.
Analysis: one summary row per seed, then compare HET vs CTRL with a permutation test or Mann-Whitney, effect size (Cliff's delta) with bootstrap CI. No outcome added after looking at results. Report null results plainly.
Runner: foreground batch, one run after another, resumable (skip finished seed/condition), prints progress.

## Expected Behavior & Edge Cases
- Plausible outcome: generalists dominate in both conditions (first manual run: 73% generalist, flat limb trend). If so, report "no difference found" and the limits.
- Extinction: log it, count it as an outcome, never exclude the run.
- Population cap (120) saturation is part of the design; log time at cap.
- NaN/inf from physics: remove the creature, count the event, fail loudly if frequent.
- Determinism check: running the same seed/condition twice must give identical CSVs.
- Runtime: estimate total time for 20 runs and report before launching the full batch.
- Local adaptation (common-garden / reciprocal transplant) is NOT part of this brief; it is a later experiment.

## Result (2026-12-09)
Batch run on a Linux cloud machine, 20/20 complete. No primary outcome significant at the Bonferroni threshold.
See `results/BRIEF-001/SUMMARY.md`.
