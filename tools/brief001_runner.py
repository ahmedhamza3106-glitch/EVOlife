"""brief001_runner.py - headless batch runner for BRIEF-001 (HET vs CTRL world).

Two conditions, paired by seed:
  * HET  = engine.default_world()   (Pond, Meadow, Mud, Ice)
  * CTRL = engine.control_world()   (one homogeneous, mean-matched world)

Every run is Ecosystem(world, EcosystemConfig(), seed=s); nothing ecological is changed.
Runs are executed one after another in the foreground (no multiprocessing).

Output per run, in ``<out>/<COND>_seed<NN>/``:
  timeseries.csv  one row per ecosystem snapshot (every 5 simulated s) + extra measures
  records.csv     one row per creature that ever lived (+ lifespan, censored, trait z-scores)
  metadata.json   written LAST (atomic), status "complete" or "failed_numerical"

A run whose metadata.json says "complete" is skipped (the batch is resumable).

Usage (from the project root, inside the venv):
  venv\\Scripts\\python.exe tools\\brief001_runner.py --timing-only 120
  venv\\Scripts\\python.exe tools\\brief001_runner.py            (full batch: 20 runs)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pymunk  # noqa: E402

import analytics  # noqa: E402
import creature as creature_module  # noqa: E402
import engine as engine_module  # noqa: E402
import evolution as evolution_module  # noqa: E402
from engine import TIME_STEP, WorldConfig, control_world, control_world_derivation, default_world  # noqa: E402
from evolution import Ecosystem, EcosystemConfig  # noqa: E402

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

CONDITIONS: Tuple[str, str] = ("HET", "CTRL")
DEFAULT_SEEDS: Tuple[int, ...] = tuple(range(1, 11))   # seeds 1..10, identical across conditions (paired)
DEFAULT_DURATION: float = 2400.0                        # simulated seconds per run (BRIEF-001)
DEFAULT_OUT: Path = ROOT / "data" / "experiments" / "BRIEF-001"

# A run FAILS if more than this fraction of all creatures that ever lived (founders + births)
# died of a numerical error (NaN/inf physics). Units: fraction (0..1). Reason: an occasional
# blow-up is tolerable and logged, but a frequent one means the physics is untrustworthy.
NAN_FAILURE_FRACTION: float = 0.01

PROGRESS_EVERY: float = 60.0        # simulated seconds between progress lines (readability)
TIMING_INTERVAL: float = 10.0       # simulated seconds per row of the --timing-only table
STATUS_COMPLETE: str = "complete"
STATUS_FAILED_NUMERICAL: str = "failed_numerical"
QUADRANT_LABELS: Tuple[str, str, str, str] = ("TL", "TR", "BL", "BR")   # biome_index order


class NumericalFailure(RuntimeError):
    """Raised when a run exceeds the NaN/inf death threshold (its metadata is still written)."""


# --------------------------------------------------------------------------- #
# Small pure helpers (unit-tested)
# --------------------------------------------------------------------------- #


def numerical_failure(deaths_numerical_error: int, founders: int, births: int,
                      fraction: float = NAN_FAILURE_FRACTION) -> bool:
    """True if numerical-error deaths exceed ``fraction`` of all creatures that ever lived."""
    if deaths_numerical_error < 0 or founders < 0 or births < 0:
        raise ValueError("counts must be >= 0")
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction must be in [0, 1], got {fraction}")
    return deaths_numerical_error > fraction * (founders + births)


def build_world(condition: str) -> Tuple[WorldConfig, Optional[dict]]:
    """The world of a condition plus (for CTRL) the full derivation of its parameters."""
    if condition == "HET":
        return default_world(), None
    if condition == "CTRL":
        base = default_world()
        return control_world(base), control_world_derivation(base)
    raise ValueError(f"unknown condition {condition!r}; expected one of {CONDITIONS}")


def run_dir_name(condition: str, seed: int) -> str:
    return f"{condition}_seed{seed:02d}"


def atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` via a temporary file + replace (no half-written file on crash)."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def read_metadata(run_dir: Path) -> Optional[dict]:
    """The run's metadata.json as a dict, or None if missing/unreadable."""
    path = run_dir / "metadata.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def git_info(repo: Path = ROOT) -> Dict[str, object]:
    """Commit hash, dirty flag and ``git status --porcelain`` output (``unknown`` if git fails)."""
    def git(*args: str) -> Optional[str]:
        try:
            result = subprocess.run(["git", *args], cwd=str(repo), capture_output=True, text=True, check=True)
        except (OSError, subprocess.CalledProcessError):
            return None
        return result.stdout

    commit = git("rev-parse", "HEAD")
    porcelain = git("status", "--porcelain")
    return {
        "commit": commit.strip() if commit is not None else "unknown",
        "dirty": True if porcelain is None else bool(porcelain.strip()),
        "status_porcelain": porcelain if porcelain is not None else "git status failed",
    }


def environment_info() -> Dict[str, str]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "pymunk": str(pymunk.version),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }


def drag_model_info(world: WorldConfig) -> Dict[str, object]:
    """Human-readable description of the drag model and the constants that define it."""
    return {
        "description": ("anisotropic LINEAR drag (resistive force theory: separate tangent/normal coefficients, "
                        "exponential velocity decay per step) + optional QUADRATIC normal drag sampled at "
                        f"{creature_module.QUAD_DRAG_SAMPLES} points along each segment (implicit step); "
                        "quadratic term is skipped when c_q == 0"),
        "drag_quadratic_per_biome": {b.name: b.drag_quadratic for b in world.biomes},
        "quadratic_enabled": any(b.drag_quadratic > 0.0 for b in world.biomes),
        "constants": {
            "TIME_STEP": TIME_STEP,
            "QUAD_DRAG_SAMPLES": creature_module.QUAD_DRAG_SAMPLES,
            "SEGMENT_DENSITY": creature_module.SEGMENT_DENSITY,
            "MOTOR_GAIN": creature_module.MOTOR_GAIN,
            "MOTOR_RATE_LIMIT": creature_module.MOTOR_RATE_LIMIT,
            "FOOD_CHECK_EVERY": engine_module.FOOD_CHECK_EVERY,
            "HUNGER_LIMIT": engine_module.HUNGER_LIMIT,
            "NAN_CHECK_EVERY": evolution_module.NAN_CHECK_EVERY,
        },
    }


# --------------------------------------------------------------------------- #
# Measurement of one snapshot
# --------------------------------------------------------------------------- #


def snapshot_row(eco: Ecosystem, snap: dict, condition: str, seed: int) -> dict:
    """One timeseries row: the ecosystem's own snapshot + BRIEF-001 measures of the living population.

    Must be called right after the ``eco.step()`` that produced ``snap`` (same population state).
    """
    alive = eco.living
    recs = [eco.records[c.id] for c in alive]
    measures = analytics.population_measures([r.traits for r in recs], [r.trait_class for r in recs],
                                             [c.segment_count for c in alive])
    return {
        "condition": condition, "seed": seed, "row_kind": "snapshot",
        **snap,
        **measures,
        "at_cap": int(snap["population"] >= eco.cfg.max_population),
    }


def records_table(eco: Ecosystem, end_time: float, condition: str, seed: int) -> pd.DataFrame:
    """records_frame() + lifespan, censored flag and trait z-scores (exploratory)."""
    frame = eco.records_frame()
    if frame.empty:
        return frame
    recs = [eco.records[int(i)] for i in frame["id"]]
    frame.insert(0, "seed", seed)
    frame.insert(0, "condition", condition)
    frame["censored"] = [int(r.death_time is None) for r in recs]
    frame["lifespan"] = [(r.death_time if r.death_time is not None else end_time) - r.birth_time for r in recs]
    z = np.array([analytics.trait_z(r.traits) for r in recs])
    for k, name in enumerate(analytics.TRAIT_NAMES):
        frame[f"z_{name}"] = z[:, k]
    return frame


# --------------------------------------------------------------------------- #
# One run
# --------------------------------------------------------------------------- #


def run_one(condition: str, seed: int, duration: float, out_root: Path, git: Dict[str, object],
            allow_dirty: bool, log: Callable[[str], None] = print,
            progress_every: float = PROGRESS_EVERY, world: Optional[WorldConfig] = None,
            extra_metadata: Optional[dict] = None, brief: str = "BRIEF-001") -> dict:
    """Simulate one (condition, seed) and write its three files. Returns the metadata dict.

    ``world`` (optional) overrides ``build_world(condition)``; later briefs (BRIEF-002) use it to run
    their own conditions with the same logging. ``extra_metadata`` is merged into metadata.json and
    ``brief`` is written as its "brief" field.

    Raises NumericalFailure (after writing all files, status "failed_numerical") if too many
    creatures died of NaN/inf physics.
    """
    if not (math.isfinite(duration) and duration > 0):
        raise ValueError(f"duration must be a positive number of seconds, got {duration}")
    if world is None:
        world, derivation = build_world(condition)
    else:
        derivation = None
    cfg = EcosystemConfig()
    run_dir = out_root / run_dir_name(condition, seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    stale = run_dir / "metadata.json"
    if stale.exists():
        stale.unlink()   # a previous failed/foreign run: its metadata must not survive a partial rerun

    label = f"[{condition} seed {seed:02d}]"
    wall_start = time.perf_counter()
    eco = Ecosystem(world, cfg, seed=seed)
    rows: List[dict] = [snapshot_row(eco, s, condition, seed) for s in eco.history]
    seen = len(eco.history)
    n_steps = int(round(duration / TIME_STEP))
    cap_steps = 0
    extinct_at: Optional[float] = None
    next_progress = progress_every

    for _ in range(n_steps):
        eco.step()
        population = eco.population
        if population >= cfg.max_population:
            cap_steps += 1
        if len(eco.history) > seen:
            for snap in eco.history[seen:]:
                rows.append(snapshot_row(eco, snap, condition, seed))
            seen = len(eco.history)
        if population == 0:
            extinct_at = eco.time
            rows.append({"condition": condition, "seed": seed, "row_kind": "extinction",
                         "time": eco.time, "population": 0, **eco.counters, "at_cap": 0})
            log(f"{label} EXTINCT at t={eco.time:.1f} s")
            break
        if eco.time >= next_progress:
            next_progress += progress_every
            wall = time.perf_counter() - wall_start
            eta = wall / eco.time * (duration - eco.time)
            log(f"{label} t={eco.time:7.1f}/{duration:.0f} s ({100 * eco.time / duration:5.1f}%)  "
                f"pop={population:3d}  wall={wall:7.1f} s  ETA={eta:7.1f} s")

    end_time = eco.time
    wall_seconds = time.perf_counter() - wall_start

    timeseries = pd.DataFrame(rows)
    atomic_write_text(run_dir / "timeseries.csv", timeseries.to_csv(index=False, lineterminator="\n"))
    records = records_table(eco, end_time, condition, seed)
    atomic_write_text(run_dir / "records.csv", records.to_csv(index=False, lineterminator="\n"))

    counters = dict(eco.counters)
    failed = numerical_failure(counters["deaths_numerical_error"], cfg.founders, counters["births"])
    engine = eco.engine
    food_counts = {b.name: sum(1 for i in engine.food_biome if i == k) for k, b in enumerate(world.biomes)}
    metadata = {
        "brief": brief,
        "status": STATUS_FAILED_NUMERICAL if failed else STATUS_COMPLETE,
        "condition": condition,
        "seed": seed,
        "duration": duration,
        "n_steps_planned": n_steps,
        "end_time": end_time,
        "extinct_at": extinct_at,
        "final_population": eco.population,
        "counters": counters,
        "nan_events": list(eco.numerical_events),
        "nan_failure_fraction": NAN_FAILURE_FRACTION,
        "time_at_cap_seconds": cap_steps * TIME_STEP,
        "wall_clock_seconds": wall_seconds,
        "food_item_counts": food_counts,
        "food_item_total": len(engine.food_x),
        "quadrants": {QUADRANT_LABELS[k]: b.name for k, b in enumerate(world.biomes)},
        "git": {**git, "allow_dirty_used": bool(allow_dirty and git.get("dirty"))},
        "environment": environment_info(),
        "drag_model": drag_model_info(world),
        "world_config": asdict(world),
        "ecosystem_config": asdict(cfg),
        "control_derivation": derivation,
        "snapshot_interval": cfg.snapshot_interval,
        **(extra_metadata or {}),
    }
    atomic_write_text(run_dir / "metadata.json", json.dumps(metadata, indent=2, default=_json_default))
    log(f"{label} finished: status={metadata['status']} end={end_time:.1f} s pop={eco.population} "
        f"births={counters['births']} wall={wall_seconds:.1f} s")
    if failed:
        raise NumericalFailure(f"{label} {counters['deaths_numerical_error']} numerical-error deaths exceed "
                               f"{NAN_FAILURE_FRACTION:.0%} of {cfg.founders + counters['births']} creatures")
    return metadata


def _json_default(value: object) -> object:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not JSON serialisable: {type(value)!r}")


# --------------------------------------------------------------------------- #
# The batch
# --------------------------------------------------------------------------- #


def run_batch(seeds: Sequence[int], conditions: Sequence[str], duration: float, out_root: Path,
              allow_dirty: bool, log: Callable[[str], None] = print) -> Dict[str, List[str]]:
    """Run every (seed, condition) pair in order, skipping completed runs. Returns a summary.

    Raises RuntimeError if the git tree is dirty without ``allow_dirty``, or (at the END of the
    batch) if any run failed numerically.
    """
    for c in conditions:
        if c not in CONDITIONS:
            raise ValueError(f"unknown condition {c!r}; expected one of {CONDITIONS}")
    git = git_info()
    if git["dirty"]:
        if not allow_dirty:
            raise RuntimeError("git working tree is dirty (uncommitted changes). Commit first so every run is "
                               "traceable to a commit, or pass --allow-dirty (recorded in metadata).\n"
                               f"git status --porcelain:\n{git['status_porcelain']}")
        log("!" * 72)
        log("WARNING: git working tree is DIRTY. Results will NOT be exactly reproducible from the commit "
            f"{git['commit']}. This is recorded in every metadata.json.")
        log("!" * 72)
    out_root.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, List[str]] = {"ran": [], "skipped": [], "failed": []}
    total = len(seeds) * len(conditions)
    index = 0
    for seed in seeds:
        for condition in conditions:
            index += 1
            name = run_dir_name(condition, seed)
            meta = read_metadata(out_root / name)
            if meta is not None and meta.get("status") == STATUS_COMPLETE:
                if meta.get("duration") != duration:
                    raise RuntimeError(f"{name} is complete with duration {meta.get('duration')} s, but "
                                       f"{duration} s was requested. Use another --out folder.")
                log(f"({index}/{total}) {name}: already complete, skipped")
                summary["skipped"].append(name)
                continue
            log(f"({index}/{total}) {name}: running {duration:.0f} simulated s")
            try:
                run_one(condition, seed, duration, out_root, git, allow_dirty, log)
            except NumericalFailure as exc:
                log(f"FAILED: {exc}")
                summary["failed"].append(name)
                continue
            summary["ran"].append(name)
    log(f"batch done: ran {len(summary['ran'])}, skipped {len(summary['skipped'])}, failed {len(summary['failed'])}")
    if summary["failed"]:
        raise RuntimeError(f"runs failed numerically: {summary['failed']}")
    return summary


# --------------------------------------------------------------------------- #
# Timing estimate
# --------------------------------------------------------------------------- #


def timing_only(seconds: float, duration: float, n_runs: int, log: Callable[[str], None] = print) -> dict:
    """Run seed 1 HET for ``seconds`` simulated s (no files) and extrapolate the batch wall time."""
    if not (math.isfinite(seconds) and seconds > 0):
        raise ValueError(f"--timing-only needs a positive number of seconds, got {seconds}")
    eco = Ecosystem(default_world(), EcosystemConfig(), seed=1)
    steps_per_interval = int(round(TIMING_INTERVAL / TIME_STEP))
    n_intervals = max(1, int(round(seconds / TIMING_INTERVAL)))
    rates: List[float] = []
    pops: List[float] = []
    log(f"timing: seed 1 HET, {n_intervals * TIMING_INTERVAL:.0f} simulated s")
    log(f"{'sim t (s)':>10} {'mean pop':>9} {'wall/sim s':>11}")
    wall_start = time.perf_counter()
    for k in range(n_intervals):
        t0 = time.perf_counter()
        pop_sum = 0
        for _ in range(steps_per_interval):
            eco.step()
            pop_sum += eco.population
        rate = (time.perf_counter() - t0) / TIMING_INTERVAL
        mean_pop = pop_sum / steps_per_interval
        rates.append(rate)
        pops.append(mean_pop)
        log(f"{eco.time:10.1f} {mean_pop:9.1f} {rate:11.3f}")
        if eco.extinct:
            log("extinct during timing run")
            break
    wall = time.perf_counter() - wall_start
    cap = EcosystemConfig().max_population
    r, p = np.array(rates), np.array(pops)
    if len(r) >= 3 and np.ptp(p) > 5:
        slope, intercept = np.polyfit(p, r, 1)
        rate_at_cap = float(intercept + slope * cap)
    else:
        slope, intercept, rate_at_cap = float("nan"), float("nan"), float(r[-1] * cap / max(p[-1], 1.0))
    est = {
        "simulated": float(eco.time), "wall": wall,
        "rate_mean": float(r.mean()), "rate_last": float(r[-1]), "pop_last": float(p[-1]),
        "fit_slope": float(slope), "fit_intercept": float(intercept), "rate_at_cap": rate_at_cap,
    }
    hours = lambda rate: rate * duration * n_runs / 3600.0  # noqa: E731
    log("")
    log(f"wall time per simulated second: mean {est['rate_mean']:.3f}, last interval {est['rate_last']:.3f} "
        f"(population ~{est['pop_last']:.0f})")
    log(f"linear fit wall/sim-s = {intercept:.4f} + {slope:.5f} * population -> at cap ({cap}): {rate_at_cap:.3f}")
    log(f"one run of {duration:.0f} s: A) at last-interval population {est['rate_last'] * duration / 60:.1f} min;"
        f"  B) at cap all the time {rate_at_cap * duration / 60:.1f} min")
    log(f"{n_runs} runs: A) {hours(est['rate_last']):.1f} h;  B) {hours(rate_at_cap):.1f} h")
    log("assumptions: cost grows ~linearly with population; A assumes the population stays at the level "
        "reached at the end of this timing run, B assumes it sits at the cap (120) for the whole run (upper "
        "estimate); CTRL is assumed to cost the same as HET; extinctions would shorten the batch.")
    return est


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BRIEF-001 runner: HET vs CTRL, paired seeds, headless.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS), help="seeds (default 1..10)")
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION, help="simulated seconds per run")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output folder")
    parser.add_argument("--allow-dirty", action="store_true", help="run even with uncommitted changes (recorded)")
    parser.add_argument("--timing-only", type=float, default=None, metavar="SECONDS",
                        help="only time seed 1 HET for SECONDS simulated s and extrapolate; writes nothing")
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds contains duplicates")
    if any(s < 0 for s in args.seeds):
        parser.error("--seeds must be >= 0")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.timing_only is not None:
        timing_only(args.timing_only, args.duration, len(args.seeds) * len(args.conditions))
        return 0
    run_batch(args.seeds, args.conditions, args.duration, args.out, args.allow_dirty)
    return 0


if __name__ == "__main__":
    sys.exit(main())
