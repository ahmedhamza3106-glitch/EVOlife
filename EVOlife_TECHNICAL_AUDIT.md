# EvoLife Technical Audit

## Scope and evidence

This is an independent inspection of the EvoLife checkout at `C:\Users\k\OneDrive\Desktop\EVOlife`. The audit reads the current working tree, including its pre-existing staged and unstaged changes; the Git worktree was not clean (`HEAD` was `54171bc`). No source code was changed.

The project is a Python application organized under `src/`, with dependencies listed in [`requirements.txt`](requirements.txt). No project README, separate design document, pyproject, or pinned dependency versions were present in the inspected root. The `src/test_env.py` file is empty. Source evidence below describes implemented code; runtime claims are only made where supported by the tests run during this audit or an existing experiment artifact. A test failure is reported rather than silently treated as expected behavior.

## 1. Architecture

### Modules and responsibilities

- [`src/main.py`](src/main.py#L60) contains `Viewer`, the Pygame application: event handling, frame timing, drawing, experiment UI, and application entry point.
- [`src/evolution.py`](src/evolution.py#L32) defines `EcosystemConfig`, `LifeRecord`, and `Ecosystem`. It owns population state, lifecycles, reproduction, and history snapshots.
- [`src/engine.py`](src/engine.py#L40) defines world/biome/food configuration and `Engine`, which owns the Pymunk space, walls, fixed food locations, and food collection.
- [`src/creature.py`](src/creature.py#L127) defines `Creature`, which turns a decoded body plan into Pymunk rigid bodies, joints, actuators, energy bookkeeping, and movement telemetry.
- [`src/genome.py`](src/genome.py#L127) defines `Genome` and `SegmentSpec`, representing the inherited gene table and decoding it into a body plan.
- [`src/analytics.py`](src/analytics.py#L54) calculates body traits, display classes/colors, and observer-only scorecards.
- [`src/experiment.py`](src/experiment.py#L46) implements experiment archiving, persistence, CSV and report generation.
- The three test modules are [`src/test_movement.py`](src/test_movement.py#L28), [`src/test_experiment_ui.py`](src/test_experiment_ui.py#L6), and the empty `src/test_env.py`.

Communication is direct Python calls and shared in-memory objects: `Viewer` owns an `Ecosystem`; the ecosystem advances an `Engine` and tracks `Creature` instances; a creature reads its `Genome`-decoded specs and adds physical parts/constraints to the engine's Pymunk space. Analytics reads ecosystem records and creature state. `Experiment` captures data from the ecosystem and writes it to disk.

### Main simulation loop

1. `Viewer.run()` ticks the Pygame clock, handles events, calls `update()`, then draws and flips the display ([`src/main.py`](src/main.py#L811)).
2. `Viewer.update()` accumulates elapsed wall time multiplied by the selected speed factor. It advances complete `TIME_STEP` intervals while within a per-frame wall-clock budget, then caps any backlog ([`src/main.py`](src/main.py#L480)).
3. Each `Ecosystem.step()` calls `Engine.step()`, handles deaths, checks reproduction on its configured cadence, and takes history snapshots on their cadence ([`src/evolution.py`](src/evolution.py#L150)).
4. `Engine.step()` calls each creature's controller/metabolism step, advances the Pymunk space, increments simulation time, and checks for food every fourth physics step ([`src/engine.py`](src/engine.py#L187)).
5. Food collection is a separate spatial-query pass, using nearby grid cells and Pymunk shape point queries ([`src/engine.py`](src/engine.py#L199)).

The fixed physics interval is `1/120` second ([`src/engine.py`](src/engine.py#L28)). Rendering is nominally 60 FPS; requested simulation speed ranges from 0.25x to 32x, but actual throughput is limited by the viewer's 30 ms per-frame simulation budget and the capped accumulator ([`src/main.py`](src/main.py#L42)).

## 2. Organism design

### Representation and body plan

A genome is an 8-row by 11-column NumPy array with gene values clipped into `[0, 1]`; row 0 is an always-present torso, and the remaining rows can describe at most seven limbs ([`src/genome.py`](src/genome.py#L39), [`src/genome.py`](src/genome.py#L127)). `Genome.decode()` builds an acyclic parent-before-child tree and maps normalized genes to segment sizes, attachment angles, joint limits, and muscle properties ([`src/genome.py`](src/genome.py#L232), [`src/genome.py`](src/genome.py#L245)).

Each segment is a rectangular Pymunk rigid body. Each child-to-parent connection is built from a pivot joint, rotary limit, and simple motor; bodies belonging to the same creature do not collide with each other ([`src/creature.py`](src/creature.py#L167)). Creature shapes are filtered to collide with arena walls, not other creatures ([`src/creature.py`](src/creature.py#L171)).

### Locomotion and control

Each limb muscle has a hand-coded periodic target: `amplitude * sin(2*pi*frequency*time + phase)`. The current joint-angle error sets motor rate through a proportional response, subject to a rate cap ([`src/creature.py`](src/creature.py#L245)). There is no neural controller or evolving sensory-to-action network in the inspected implementation. Genes can alter the oscillators' parameters and limb structures, but the control form itself is fixed.

The world has no gravity. Each segment receives custom direction-dependent damping: motion along its long axis and motion across it use separate local medium coefficients; the implementation applies exponential velocity decay ([`src/creature.py`](src/creature.py#L84)). Consequently, locomotion depends on joint actuation interacting with body shape and the biome's anisotropic drag.

### Sensors and decision-making

No organism sensor subsystem is implemented: there are no sensor genes, sensory inputs, internal neural states, or perception/action decision loop. Food seeking is not a creature decision. The engine tests whether nearby food points overlap any creature shape and awards energy on contact ([`src/engine.py`](src/engine.py#L199)). The periodic joint controller is the only implemented movement-control mechanism.

## 3. Genetics and evolution

- **Genome:** normalized numeric table with genes for segment activation, parent, attachment angle, length, width, joint limit, amplitude, frequency, phase, strength, and organism-level clutch size ([`src/genome.py`](src/genome.py#L43)).
- **Initial population:** founder genomes are random; `Genome.default()` is a hand-designed torso-and-two-limb test/demo ancestor, not the default founder source in `Ecosystem` ([`src/genome.py`](src/genome.py#L142), [`src/evolution.py`](src/evolution.py#L105)).
- **Heredity and mutation:** reproduction is asexual. Offspring receive copies with per-gene Gaussian nudges and independent random-reset mutations; values are clipped to `[0,1]` ([`src/genome.py`](src/genome.py#L183), [`src/evolution.py`](src/evolution.py#L201)). There is no crossover.
- **Reproduction and survival:** creatures must reach maturity, have sufficient energy, and be beyond their reproduction cooldown. Clutch size is inherited, limited to 1–5, and actual litter size is additionally limited by parental energy and the population cap ([`src/evolution.py`](src/evolution.py#L32), [`src/evolution.py`](src/evolution.py#L201)). Starvation and maximum age are the implemented death causes ([`src/evolution.py`](src/evolution.py#L168)).
- **Selection:** there is no fitness score that chooses parents. Individuals that acquire energy can reproduce; insufficient energy causes starvation. Trait classes and scorecards are for display and analysis, not used to select parents ([`src/evolution.py`](src/evolution.py#L201), [`src/analytics.py`](src/analytics.py#L113)).
- **Emergent adaptation:** selection among inherited morphology and gait parameters can arise through resource-dependent survival and reproduction. However, the available adaptations are bounded by the fixed gene schema and the fixed oscillator controller. There is no implementation evidence for evolved perception, learned decision-making, or arbitrary new behaviors.

## 4. Environment and ecology

`default_world()` defines a rectangular 2-by-2 arrangement of four biomes (Pond, Meadow, Mud, Ice), each with separate drag coefficients, food kind/energy/regrowth interval/density, and display tint ([`src/engine.py`](src/engine.py#L66)). The default arena is 2400 by 1500 world units ([`src/engine.py`](src/engine.py#L59)).

Food positions are sampled once when the engine is built. Each item retains a fixed location and biome; after consumption it becomes available again after that biome's configured regrowth time ([`src/engine.py`](src/engine.py#L150)). This is spatially fixed, renewable food, not a growing or moving organism/resource field.

Creature energy capacity scales with body mass. Living and muscle actuation consume energy; food replenishes stored energy up to capacity; zero energy causes starvation ([`src/creature.py`](src/creature.py#L51), [`src/creature.py`](src/creature.py#L245), [`src/creature.py`](src/creature.py#L294), [`src/creature.py`](src/creature.py#L304)). Creatures at or above 99% energy do not eat, leaving available food for others ([`src/engine.py`](src/engine.py#L30)).

Resource competition is indirect and contact-based: several creatures can approach the same finite food site, which remains unavailable until regrowth. The implementation loops over creatures and items; no explicit contest, territoriality, group cooperation, or social interaction is present. Predation and scavenging are not implemented. Creature-creature collisions are filtered out ([`src/creature.py`](src/creature.py#L171)). Environmental pressures are the four biome-specific movement/food regimes, energy expenditure, starvation, age limits, and population cap.

## 5. Physics and simulation

Pymunk supplies the rigid-body physics space. Arena boundary walls are static Pymunk segments; creature bodies are box polygons with density, friction, and zero elasticity ([`src/engine.py`](src/engine.py#L137), [`src/creature.py`](src/creature.py#L214)). The world is top-down, gravity-free, and uses the custom anisotropic velocity damping described above. Collision handling is therefore wall/body physics plus food-contact queries, not inter-organism combat or body collisions.

Simulation time is advanced in equal `1/120`-second steps by default. Food checks are decimated to one per four physics steps. The engine maintains a 100-unit spatial hash of food positions and only searches cells within a creature reach radius before performing the precise shape query ([`src/engine.py`](src/engine.py#L28), [`src/engine.py`](src/engine.py#L150), [`src/engine.py`](src/engine.py#L199)).

Scalability safeguards in the defaults include a maximum of 120 living creatures and eight genome segments, but no benchmark, adaptive spatial index for creature interactions, parallel update system, or measured maximum population is supplied. The food grid reduces food candidate searches; it does not remove per-creature stepping or Pymunk body/constraint work.

## 6. Data and scientific experiments

### Runtime and metrics

`Ecosystem.history` stores periodic population snapshots: births/deaths, mean limbs/generation/energy/clutch/speed/path/displacement, movement fractions, trait-class counts, and biome population/movement summaries ([`src/evolution.py`](src/evolution.py#L250)). `LifeRecord` stores identity, parent/founder/generation, birth/death time and biome, trait class, clutch/offspring, diet/energy, and movement measurements ([`src/evolution.py`](src/evolution.py#L54)). Genome arrays and trait vectors exist in in-memory records but are removed from `records_frame()` output ([`src/evolution.py`](src/evolution.py#L279)).

Some final lifetime fields are only copied into a life record when the creature dies. Thus, for living creatures, serialized/exported records can contain default-zero lifetime measurements rather than current values; this is also asserted as current behavior in [`src/test_movement.py`](src/test_movement.py#L181).

### Experiments and reproducibility

`ExperimentArchive` writes a JSON index and per-experiment JSON, observations, history and creature-record CSVs, Markdown/HTML reports, and AI-context text ([`src/experiment.py`](src/experiment.py#L46), [`src/experiment.py`](src/experiment.py#L434), [`src/experiment.py`](src/experiment.py#L481)). The UI accepts research question, objective, hypothesis, expected outcome, variables, and notes. `compare_experiments()` reports metadata differences and row counts; it does not perform statistical inference ([`src/experiment.py`](src/experiment.py#L177)).

An integer seed initializes a `SeedSequence` split into separate world-food and population random streams ([`src/evolution.py`](src/evolution.py#L87)). Experiment initial conditions record the seed, selected world/energy settings, mutation parameters, population limits, and time step ([`src/experiment.py`](src/experiment.py#L350)). The inspected persistence does not record PRNG state, source revision, full Python/package environment, or every reproduction setting; live mutation scaling can also be changed interactively ([`src/main.py`](src/main.py#L421)). Thus the seed and recorded settings aid repeatability but are not a complete replay snapshot.

The archive's declared unavailable data includes raw video and a genome-level lineage graph ([`src/experiment.py`](src/experiment.py#L251)). Parent/founder/generation identifiers are recorded, but exported record tables omit genotypes. No statistical hypothesis-testing framework, causal attribution, multi-seed batch runner, or formal experiment-control enforcement was found in the inspected files.

The checkout contains one prior experiment artifact at `experiments/EXP-0001/`; it demonstrates the report format and recorded data, not a general validation of scientific conclusions.

## 7. Visualization and user experience

`Viewer` uses Pygame surfaces and primitive drawing, rendering biome rectangles, food dots, creature body polygons, energy bars, selection outlines, and a selected-creature movement trail ([`src/main.py`](src/main.py#L510), [`src/main.py`](src/main.py#L549)). Organisms are colored by the strongest normalized body trait; brightness reflects energy ([`src/analytics.py`](src/analytics.py#L92)).

The side panel shows population/death/birth counters, trait-class distribution, biome counts, a short population/limb history plot, selected creature age/energy/traits/diet/muscle activity, and observer-only scorecards ([`src/main.py`](src/main.py#L611), [`src/main.py`](src/main.py#L652), [`src/main.py`](src/main.py#L668), [`src/main.py`](src/main.py#L723)). Input includes pause/speed controls, camera pan/zoom/follow, creature selection, food visibility, world reset, mutation-rate scaling, experiment creation/notes/archive access ([`src/main.py`](src/main.py#L318), [`src/main.py`](src/main.py#L421)).

The viewer supports a headless Pygame surface for UI testing, but no separate web renderer or GPU visualization path was found. There is no neural/sensory inspector because no organism neural network is implemented.

## 8. Performance

The simulation runs on the CPU using Python, NumPy, Pymunk, and Pygame. `requirements.txt` also lists pandas and matplotlib; there are no versions pinned and no GPU dependency. The source invokes no GPU API.

The main cost scales with living creature count, segments per creature, joint constraints, physics stepping, and periodic food candidate checks. The fixed caps and food-cell grid are described above. The interactive viewer limits physics work to a 30 ms budget per frame, drops simulation backlog above 0.5 seconds, and reports achieved speed ([`src/main.py`](src/main.py#L47), [`src/main.py`](src/main.py#L480)). These are responsiveness controls, not evidence of a particular throughput. Experiment snapshots serialize runtime data and write CSV/JSON; repeated persistence may add I/O cost, but no profiling data is included.

## Tests and verification

The existing tests cover movement telemetry, death-recorded movement values, history/export shape, and experiment UI lifecycle. `Genome._self_test()` checks gene decoding, clone/load, clutch, and mutation properties when the module is run directly; it is not a pytest test ([`src/genome.py`](src/genome.py#L308)).

Audit verification ran:

```text
python -m pytest -p no:cacheprovider src\test_env.py src\test_movement.py src\test_experiment_ui.py -q
11 passed, 1 failed
```

The failure is `test_experiment_ui_lifecycle_with_temp_archive` at [`src/test_experiment_ui.py`](src/test_experiment_ui.py#L31): after four physics steps the archived latest history time was `0.008333333333333333`, while ecosystem time was `0.03333333333333333`. The test expects the experiment's latest captured history row to equal current simulation time. This is an observed mismatch in current behavior; this read-only audit did not change it.

## Unresolved questions and limitations

- No README or standalone project architecture/scientific-method documentation was present in the inspected checkout.
- Physics realism and locomotion validity beyond the code's simple drag/joint model have not been independently established by this audit.
- There are no implemented sensory inputs or evolved neural decisions, so claims about organisms learning or choosing behavior would be unsupported.
- Predation, scavenging, moving/growing food, and creature-to-creature physical interactions are absent from this implementation.
- Complete run replay and cross-machine numerical determinism are not established; seeds are stored, but PRNG state, source/dependency versions, and all mutable runtime settings are not.
- The experiment comparison facility is descriptive metadata/row-count comparison, not a scientific statistical analysis tool.
- The current pytest result includes one failure in experiment snapshot timing as detailed above.
- The working tree contained pre-existing staged and unstaged changes when inspected; findings are about the effective working-tree files, not a clean commit-only checkout.
