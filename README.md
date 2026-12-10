# EvoLife: digital creatures that evolve without a fitness function

![Two worlds after about 11 simulated minutes. Left: the baseline world. Right: the same world with food that is 10x denser but grows back 10x more slowly in each spot.](docs/base_vs_dep_k10.gif)

*Left: the baseline world. Right: the same world with food that is 10 times denser but regrows 10 times more slowly where it was eaten (the total food supply is the same). Each coloured shape is one creature; colour shows which body trait its lineage leans on. Seed 1 of the pilot, simulated time 600 to 720 s.*

EvoLife is a small 2D artificial-life sandbox in Python. Creatures have an evolvable body (a tree of rectangular segments joined by motors) and an evolvable rhythm controller (one sine-wave oscillator per joint). They live in a top-down physics world, eat, spend energy, and reproduce asexually when they have enough energy. **Nothing scores them.** There is no fitness function, no distance reward and no chosen parents. Whatever spreads, spreads because it found food, survived and had offspring in that environment.

The project is a personal learning project by a medical student, built with a lot of AI help (see [How this was made](#how-this-was-made)). It is a sandbox with two small, honest experiments, not a research platform.

## The idea in one paragraph

Real evolution has no scoreboard: the environment decides. EvoLife tries to keep that rule strictly. You design the **environment** (how dense the food is, how fast it grows back, how thick the "water" is), and you watch which bodies and rhythms take over. Moving costs energy and standing still is allowed, so a creature that never moves is a valid strategy if the environment lets it live.

## How it works

- **Genome**: an 8 x 11 table of numbers in [0, 1]. Each row can become one body segment: on/off, parent segment, attach angle, length, width, joint limit, oscillator amplitude, frequency and phase, motor strength. One gene sets litter size (1 to 5). Children copy the parent's genome with fairly large mutations. Bodies are always valid because each segment can only attach to an earlier one (a tree).
- **Body and controller**: each segment is a [pymunk](https://www.pymunk.org/) rigid body; each joint is a pivot plus an angle limit plus a motor. The motor follows `amplitude * sin(2*pi*frequency*t + phase)`. No neural network and no senses: the rhythm is fixed for life.
- **Moving in a top-down world**: there is no gravity. Creatures move like small swimmers, through **anisotropic drag** (pushing sideways through the fluid is much harder than sliding along a segment's length, as in resistive force theory for worms and sperm cells). A symmetric wiggle goes nowhere; the right asymmetric rhythm does.
- **Energy**: every creature pays a basal cost per unit mass plus a cost for mechanical motor work. Eating food adds energy. Running out of energy is death. A mature creature with enough stored energy gives birth to 1 to 5 children, splitting its energy with them.
- **World**: four biomes (Pond, Meadow, Mud, Ice) that differ in drag and in food type, density and regrowth time. Food is eaten on contact and grows back after a delay in the same place. Population is capped at 120.
- **Colours (decided before any results)**: each creature is coloured by the trait its body emphasises most compared with random genomes. Purple = many limbs, red = size, blue = reach, green = agility, yellow = power, grey = generalist. Darker = hungrier. Colours are for watching only and never affect survival.

## Run it

Built for Python 3.14 on Windows 11. Tested here with Python 3.13 on Linux.

```bash
git clone https://github.com/ahmedhamza3106-glitch/EVOlife.git
cd EVOlife
python -m venv venv
# Windows: venv\Scripts\activate      macOS/Linux: source venv/bin/activate
pip install -r requirements.txt

python src/genome.py           # quick self-test of the genome
python src/main.py             # open the viewer (seed 1)
python src/main.py 7           # another seed: same seed = same world and founders
python src/main.py 7 --k 10    # the "denser but slower-regrowing food" world from experiment 2
```

Viewer controls:

| Mouse | | Keyboard | |
|---|---|---|---|
| left click | inspect a creature | Space | pause / resume |
| right drag | move the camera | Up / Down | faster / slower (down to 0.25x for slow motion) |
| wheel | zoom | Tab | next creature |
| | | F | follow the selected creature |
| | | M / N | more / fewer mutations (live) |
| | | H | show / hide food |
| | | C | fit the whole arena |
| | | G | new world, R restart this world, Esc quit |

Tests: `pip install pytest` then `python -m pytest -q` (69 tests). They run headless; set `SDL_VIDEODRIVER=dummy` if no display is available. GitHub Actions runs them on Windows and Ubuntu with Python 3.14 on every pull request.

## Results

Both experiments used the **run (seed) as the unit**, not individual creatures, ran 2400 simulated seconds per run, and compared conditions in pairs that share the same founders. Each design was written down in [`briefs/`](briefs/) before the runs.

### Experiment 1: mixed biomes vs a uniform world (null result)

*Question:* does a world with four different biomes produce different body plans than a uniform control world with the same average conditions?

*Result:* **no pre-registered outcome passed the corrected threshold** (Bonferroni, alpha = 0.05/3, 10 seed pairs). Single-segment bodies leaned higher in the mixed world (0.41 vs 0.12, 9 of 10 pairs, p = 0.049), which is a hint to replicate, not a finding. Mean limb count p = 0.35; class-share profile p = 0.065. Details: [`results/BRIEF-001/analysis/results.md`](results/BRIEF-001/analysis/results.md).

### Experiment 2: food that is denser but slower to regrow

*Question:* in the baseline world about a third of creatures are single-segment bodies that barely move. If food is made **10x denser but each item regrows 10x more slowly** (same total supply, so the environment, not a rule, makes "staying put" exhaust the local food), do those bodies lose out?

*Result (one planned primary outcome, seeds 11 to 20, parameters frozen from a pilot on different seeds):*

| | baseline | denser, slower food (k = 10) |
|---|---|---|
| **Share of single-segment bodies** (last 20% of each run) | **0.318** | **0.016** |

Lower in **10 of 10** seed pairs; exact paired sign-flip p = 0.002; Cliff's delta -0.86 (95% bootstrap CI -1.00 to -0.64).

Exploratory (no significance claim): mean net displacement of living creatures 81 -> 151 px, mean limb count 1.18 -> 2.21.

![Single-segment share over time, baseline vs denser slower-regrowing food](results/BRIEF-002/single_segment_share_over_time.png)

Details, all secondary outcomes and plots: [`results/BRIEF-002/results.md`](results/BRIEF-002/results.md). Pilot and visuals: [`results/BRIEF-002-pilot/`](results/BRIEF-002-pilot/).

## Honest limits

- **Why it happens is not shown.** Two explanations fit experiment 2 and were not separated: (a) moving to new food pays when local food runs out; (b) with 10x denser food, a body with more limbs sweeps over more food items even without travelling far. The doubled displacement fits (a) but does not rule out (b).
- **Start-up windfall.** k = 10 also means 10x more food standing at t = 0. The difference lasts long after the slowest regrowth time (600 s), but the windfall itself was not controlled for.
- **Small n.** 10 seeds per condition. With 10 pairs the smallest possible exact p is 0.002, so experiment 2 hit the floor.
- **One machine, not the target one.** All batch runs were headless on a Linux cloud machine (Python 3.13, pymunk 7.4), not on the Windows 11 / Python 3.14 setup the project was built for. The same seed on another platform may not reproduce the exact numbers. The test suite passes on Windows (GitHub Actions, Python 3.14), but the experiments were not re-run there, and the viewer window has not yet been checked by hand on Windows for this version.
- **Population cap.** Runs sat at the cap of 120 most of the time; its effect was not studied.
- **Simplifications.** Energy is linear in mass (real metabolism scales roughly with mass^0.75), creatures have no senses, mutation load is high, and creatures do not collide with each other.
- **Local adaptation to biomes is not demonstrated.** Experiment 1 was null.

## Future work (not planned right now)

- Test environment-specific local adaptation directly: common-garden and reciprocal-transplant assays (move evolved lineages into the other biome and compare).
- A gradual difficulty ramp instead of a sudden change of world.
- Separate the two explanations for experiment 2 (for example, denser food without slower regrowth).
- Drifting fertile food patches combined with simple sensing (a hunger-modulated oscillator). Patches without sensing were piloted and added nothing.
- Allometric (mass^0.75) energy scaling; sexual reproduction in dense areas.

## Project layout

```
src/        genome.py, creature.py, engine.py, evolution.py, analytics.py, main.py (+ experiment.py, tests)
tools/      headless batch runners and analysis scripts for each experiment
briefs/     the written plan for each experiment, made before the runs
results/    committed results, plots and per-run summaries
docs/       README media
```

Reproduce experiment 2 (slow: one 2400 s run takes roughly 15 to 25 minutes, so 20 runs take several hours in one process; we split seeds across 4 parallel processes for about 100 minutes): `python tools/brief002_runner.py --conditions BASE DEP --k 10 --seeds 11 12 13 14 15 16 17 18 19 20`, then `python tools/brief002_analysis.py`. Check each script's `--help` for options.

## Related work

EvoLife borrows its spirit from classic artificial-life work. It is far simpler than any of these.

- Karl Sims, "Evolving Virtual Creatures", *SIGGRAPH '94 Proceedings*, Computer Graphics, Annual Conference Series, 1994, pp. 15-22. Evolved bodies and controllers together in physics, but with a fitness function.
- Larry Yaeger, "Computational Genetics, Physiology, Metabolism, Neural Systems, Learning, Vision, and Behavior or PolyWorld: Life in a New Context", in C. G. Langton (ed.), *Artificial Life III*, Addison-Wesley, 1994. An ecological world where selection comes from eating, surviving and mating.
- Thomas S. Ray, "An Approach to the Synthesis of Life", in C. Langton, C. Taylor, J. D. Farmer, S. Rasmussen (eds.), *Artificial Life II*, Santa Fe Institute Studies in the Sciences of Complexity, vol. X, Addison-Wesley, 1991, pp. 371-408 (Tierra). Self-replicating programs evolving with no explicit fitness function.

## How this was made

I am a medical student learning programming, and this project was built with heavy AI assistance. Claude (Anthropic) wrote most of the core code, the experiment runners and analyses, and helped design the experiments; Gemini helped with the first setup and GitHub Copilot with inline edits. I made the design decisions (no fitness function, top-down world, oscillator bodies, what to test and which thresholds count), reviewed the results and asked for the honest limits above. Errors are possible; issues are welcome.

## License

[MIT](LICENSE)
