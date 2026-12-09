"""drag_benchmark.py - does quadratic (water-like) drag let random bodies swim?

For several values of the quadratic drag coefficient c_q (same value in every biome), the SAME
random genomes are each simulated ALONE at the centre of Meadow for a fixed time, and we measure
how far they get. This is a MEASUREMENT of the physics only: nothing here feeds back into
evolution, and nothing is scored or selected.

Starvation is switched off for the test by giving the bodies a huge energy store
(capacity_per_mass is raised; basal and muscle costs are unchanged and still recorded), so a
death can never cut a trajectory short. Food can still be eaten but does not affect motion.

Outputs (folder data/benchmarks/drag_quadratic/, ignored by git):
  results.csv   one row per (c_q, genome)
  compare.gif   6 genomes, left column c_q = 0, right column the c_q with the best median displacement
  compare_final.png   the last frame of the GIF

Run from the project root:
  venv\\Scripts\\python.exe tools\\drag_benchmark.py
"""

from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")   # draw offscreen, no window
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
SRC_DIR: Path = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd
import pygame
from PIL import Image

from creature import Creature
from engine import TIME_STEP, Engine, WorldConfig, default_world, with_quadratic_drag
from genome import Genome

# --------------------------------------------------------------------------- #
# Benchmark settings (all measurement-only; none of these change the simulation's defaults)
# --------------------------------------------------------------------------- #

# Force per px of length per (px/s)^2. The planned sweep was 0..0.01; at those values the effect was
# small (a few px), so the sweep was extended to 0.03 and 0.1 to see where the trend goes.
C_Q_VALUES: Tuple[float, ...] = (0.0, 0.001, 0.003, 0.01, 0.03, 0.1)
N_GENOMES: int = 40                 # random genomes, identical for every c_q
GENOME_SEED: int = 20261209         # root of the SeedSequence the genomes are drawn from
SIM_SECONDS: float = 15.0           # simulated time per creature (s)
MEADOW_INDEX: int = 1               # biome where every creature starts (top-right)
MOVING_THRESHOLD_PX: float = 10.0   # net displacement above which a creature counts as "moving" (px)
NO_STARVATION_CAPACITY: float = 1.0e9   # energy per unit mass: large enough that nobody starves in 15 s

GIF_GENOMES: int = 6                # rows in the comparison GIF
GIF_FPS: float = 10.0               # frames per simulated second in the GIF
CELL_PX: int = 260                  # side of one GIF cell (px)
LABEL_PX: int = 34                  # height of the header strip (px)
TRAIL_RGB: Tuple[int, int, int] = (40, 90, 200)
BODY_RGB: Tuple[int, int, int] = (60, 60, 60)
TORSO_RGB: Tuple[int, int, int] = (20, 20, 20)
BG_RGB: Tuple[int, int, int] = (226, 236, 205)   # Meadow tint from default_world

OUT_DIR: Path = PROJECT_ROOT / "data" / "benchmarks" / "drag_quadratic"


@dataclass
class RunResult:
    """Measurements for one creature at one c_q."""

    c_q: float
    genome_index: int
    segments: int
    net_displacement: float
    path_length: float
    left_meadow: bool
    has_nan: bool
    muscle_energy: float      # energy spent on muscles (total spent minus basal), abstract units
    wall_seconds: float       # real time the simulation took (s)
    frames: List[List[List[Tuple[float, float]]]]   # per GIF frame: list of segment polygons (world px)
    trail: List[Tuple[float, float]]               # torso position at every GIF frame


def make_genomes(n: int, seed: int) -> List[Genome]:
    """``n`` random genomes from independent child streams of one SeedSequence."""
    return [Genome.random(np.random.default_rng(child)) for child in np.random.SeedSequence(seed).spawn(n)]


def benchmark_world(c_q: float) -> WorldConfig:
    """default_world with quadratic drag c_q everywhere and starvation disabled (costs unchanged)."""
    world = with_quadratic_drag(default_world(), c_q)
    return replace(world, energy=replace(world.energy, capacity_per_mass=NO_STARVATION_CAPACITY))


def run_one(genome: Genome, index: int, c_q: float, record_frames: bool) -> RunResult:
    """Simulate one creature alone in Meadow for SIM_SECONDS."""
    world = benchmark_world(c_q)
    engine = Engine(world, seed=0)
    creature = Creature(genome, 1, world.energy)
    x0, y0, x1, y1 = engine.biome_rect(MEADOW_INDEX)
    engine.add_creature(creature, ((x0 + x1) / 2, (y0 + y1) / 2), 0.0)

    steps = int(round(SIM_SECONDS / TIME_STEP))
    frame_every = max(1, int(round(1.0 / (GIF_FPS * TIME_STEP))))
    frames: List[List[List[Tuple[float, float]]]] = []
    trail: List[Tuple[float, float]] = []
    left_meadow = False
    has_nan = False

    def snapshot() -> None:
        polys = []
        for shape in creature.shapes:
            body = shape.body
            polys.append([(p.x, p.y) for p in (body.local_to_world(v) for v in shape.get_vertices())])
        frames.append(polys)
        trail.append(creature.position)

    if record_frames:
        snapshot()
    start = time.perf_counter()
    for step in range(1, steps + 1):
        engine.step()
        x, y = creature.position
        if not (math.isfinite(x) and math.isfinite(y)):
            has_nan = True
            break
        if engine.biome_index(x, y) != MEADOW_INDEX:
            left_meadow = True
        if record_frames and step % frame_every == 0:
            snapshot()
    wall = time.perf_counter() - start

    if not creature.alive:
        raise RuntimeError(f"genome {index} starved at c_q={c_q}; the no-starvation setting failed")
    basal = world.energy.basal_per_mass * creature.total_mass * creature.age
    return RunResult(
        c_q=c_q, genome_index=index, segments=creature.segment_count,
        net_displacement=float("nan") if has_nan else creature.net_displacement,
        path_length=float("nan") if has_nan else creature.path_length,
        left_meadow=left_meadow, has_nan=has_nan, muscle_energy=creature.energy_spent - basal,
        wall_seconds=wall, frames=frames, trail=trail,
    )


# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #


def seg_group(n: int) -> str:
    return "1" if n == 1 else ("2" if n == 2 else "3+")


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """One row per c_q: median / IQR displacement, share moving, median by segment group."""
    rows = []
    base = df[df["c_q"] == 0.0].set_index("genome_index")["net_displacement"]
    for c_q, g in df.groupby("c_q"):
        d = g["net_displacement"]
        paired = g.set_index("genome_index")["net_displacement"] - base   # same genome, minus c_q = 0
        row: Dict[str, object] = {
            "c_q": c_q,
            "median_disp": d.median(),
            "IQR_disp": d.quantile(0.75) - d.quantile(0.25),
            "share_>10px": (d > MOVING_THRESHOLD_PX).mean(),
            "med_paired_gain": paired.median(),
            "share_gain>0": (paired > 1e-6).mean(),
            "median_path": g["path_length"].median(),
            "median_muscle_E": g["muscle_energy"].median(),
            "nan_runs": int(g["has_nan"].sum()),
            "left_meadow": int(g["left_meadow"].sum()),
        }
        for grp in ("1", "2", "3+"):
            sub = g[g["segments"].map(seg_group) == grp]["net_displacement"]
            row[f"med_disp_seg{grp} (n={len(sub)})"] = sub.median() if len(sub) else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# GIF
# --------------------------------------------------------------------------- #


def draw_cell(surface: pygame.Surface, origin: Tuple[int, int], run: RunResult, frame: int,
              centre: Tuple[float, float], scale: float, font: pygame.font.Font) -> None:
    """Draw one creature (frame ``frame``) with a fading trail into a CELL_PX square at ``origin``."""
    ox, oy = origin
    pygame.draw.rect(surface, BG_RGB, (ox, oy, CELL_PX, CELL_PX))
    pygame.draw.rect(surface, (150, 150, 150), (ox, oy, CELL_PX, CELL_PX), 1)

    def to_px(p: Tuple[float, float]) -> Tuple[float, float]:
        return ox + CELL_PX / 2 + (p[0] - centre[0]) * scale, oy + CELL_PX / 2 + (p[1] - centre[1]) * scale

    k = min(frame, len(run.frames) - 1)
    for s, poly in enumerate(run.frames[k]):
        pygame.draw.polygon(surface, TORSO_RGB if s == 0 else BODY_RGB, [to_px(p) for p in poly])
    # The trail is drawn ON TOP of the body: displacements are often smaller than the body itself.
    trail = run.trail[: k + 1]
    for i in range(1, len(trail)):
        fade = i / len(trail)   # older points are paler
        colour = tuple(int(bg + (tc - bg) * fade) for bg, tc in zip(BG_RGB, TRAIL_RGB))
        pygame.draw.line(surface, colour, to_px(trail[i - 1]), to_px(trail[i]), 2)
    pygame.draw.circle(surface, (220, 50, 50), to_px(run.trail[0]), 4)   # start point
    text = font.render(f"g{run.genome_index} seg={run.segments} d={run.net_displacement:.0f}px", True, (0, 0, 0))
    surface.blit(text, (ox + 4, oy + 4))


def make_gif(pairs: Sequence[Tuple[RunResult, RunResult]], best_c_q: float) -> Tuple[Path, Path]:
    """Left column c_q = 0, right column ``best_c_q``; same scale within each row."""
    pygame.init()
    font = pygame.font.Font(None, 18)
    big = pygame.font.Font(None, 24)
    width, height = 2 * CELL_PX, LABEL_PX + len(pairs) * CELL_PX
    surface = pygame.Surface((width, height))
    n_frames = max(len(r.frames) for pair in pairs for r in pair)

    layouts = []
    for a, b in pairs:
        pts = [p for r in (a, b) for fr in r.frames for poly in fr for p in poly]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        centre = ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)
        extent = max(max(xs) - min(xs), max(ys) - min(ys), 80.0)
        layouts.append((centre, 0.9 * CELL_PX / extent))

    images: List[Image.Image] = []
    for f in range(n_frames):
        surface.fill((255, 255, 255))
        t = min(f, n_frames - 1) / GIF_FPS
        surface.blit(big.render(f"c_q = 0 (linear only)", True, (0, 0, 0)), (6, 8))
        surface.blit(big.render(f"c_q = {best_c_q:g}   t={t:4.1f}s", True, (0, 0, 0)), (CELL_PX + 6, 8))
        for row, ((a, b), (centre, scale)) in enumerate(zip(pairs, layouts)):
            y = LABEL_PX + row * CELL_PX
            draw_cell(surface, (0, y), a, f, centre, scale, font)
            draw_cell(surface, (CELL_PX, y), b, f, centre, scale, font)
        raw = pygame.image.tobytes(surface, "RGB")
        images.append(Image.frombytes("RGB", (width, height), raw))
    pygame.quit()

    gif_path = OUT_DIR / "compare.gif"
    png_path = OUT_DIR / "compare_final.png"
    images[0].save(gif_path, save_all=True, append_images=images[1:], duration=int(1000 / GIF_FPS), loop=0,
                   optimize=True)
    images[-1].save(png_path)
    return gif_path, png_path


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    genomes = make_genomes(N_GENOMES, GENOME_SEED)
    results: List[RunResult] = []
    for c_q in C_Q_VALUES:
        for i, genome in enumerate(genomes):
            results.append(run_one(genome, i, c_q, record_frames=False))
        print(f"c_q={c_q:g} done ({time.perf_counter() - t0:.1f}s elapsed)", flush=True)

    df = pd.DataFrame([{k: v for k, v in r.__dict__.items() if k not in ("frames", "trail")} for r in results])
    df.to_csv(OUT_DIR / "results.csv", index=False)

    summary = summarise(df)
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.3g}".format):
        print(summary.to_string(index=False))

    steps = int(round(SIM_SECONDS / TIME_STEP))
    for c_q, g in df.groupby("c_q"):
        per_seg_step = g["wall_seconds"].sum() / (g["segments"].sum() * steps)
        print(f"timing c_q={c_q:g}: {1e6 * g['wall_seconds'].sum() / (len(g) * steps):.1f} us per creature-step, "
              f"{1e6 * per_seg_step:.2f} us per segment-step")

    positive = summary[summary["c_q"] > 0]
    best_c_q = float(positive.loc[positive["median_disp"].idxmax(), "c_q"])
    # GIF genomes: the first GIF_GENOMES genomes (by index) with >= 2 segments - chosen before
    # looking at results, so the GIF is not cherry-picked.
    chosen = [i for i, g in enumerate(genomes) if len(g.decode()) >= 2][:GIF_GENOMES]
    pairs = [(run_one(genomes[i], i, 0.0, True), run_one(genomes[i], i, best_c_q, True)) for i in chosen]
    gif_path, png_path = make_gif(pairs, best_c_q)
    print(f"best c_q (median displacement): {best_c_q:g}; GIF genomes: {chosen}")
    print(f"wrote {OUT_DIR / 'results.csv'}\nwrote {gif_path}\nwrote {png_path}")
    print(f"total runtime {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
