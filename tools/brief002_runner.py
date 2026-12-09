"""brief002_runner.py - headless runner for BRIEF-002 (local depletion + drifting fertile patches).

Three conditions, paired by seed (same founders in every condition, as in BRIEF-001):
  * BASE       = engine.default_world()                                  (current world)
  * DEP        = with_depletion(default_world(), k)                      (density x k, regrowth x k)
  * DEP_PATCH  = with_patches(with_depletion(default_world(), k), patches)

The TOTAL energy supply rate of every biome is the same in all three conditions (checked here and
written to metadata.json). Nothing about creatures, movement cost or reproduction is changed.

Each run writes the same three files as BRIEF-001 (timeseries.csv, records.csv, metadata.json) into
``<out>/<RUN>_seed<NN>/`` where RUN encodes the condition and its parameters, e.g. ``DEP_k3``.
Runs are sequential inside one process; to use several CPU cores, start one process per condition
or per seed (each with its own --conditions / --seeds), as was done for BRIEF-001.

Usage (from the project root, inside the venv):
  venv\\Scripts\\python.exe tools\\brief002_runner.py --conditions DEP --k 3 --seeds 1 2 3 --duration 1200
  venv\\Scripts\\python.exe tools\\brief002_runner.py --conditions DEP_PATCH --k 3 --n-patches 3
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT / "src", ROOT / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import brief001_runner as base_runner  # noqa: E402
from engine import (PatchConfig, WorldConfig, default_world, food_item_counts, supply_rates,  # noqa: E402
                    with_depletion, with_patches)

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

CONDITIONS: Tuple[str, str, str] = ("BASE", "DEP", "DEP_PATCH")
DEFAULT_SEEDS: Tuple[int, ...] = (1, 2, 3)            # pilot seeds (Step A); Step B uses 1..10
DEFAULT_DURATION: float = 1200.0                      # simulated s; pilot is shorter than Step B (2400 s)
DEFAULT_OUT: Path = ROOT / "data" / "experiments" / "BRIEF-002-pilot"
DEFAULT_K: float = 3.0                                # pilot candidate; the user approves the final k
SUPPLY_TOLERANCE: float = 0.01                        # max relative supply difference vs BASE (1%, BRIEF-002)


# --------------------------------------------------------------------------- #
# World construction
# --------------------------------------------------------------------------- #


def run_label(condition: str, k: float) -> str:
    """Folder prefix of a run: BASE, DEP_k3, DEP_PATCH_k3 (k written without trailing zeros)."""
    if condition == "BASE":
        return "BASE"
    if condition in ("DEP", "DEP_PATCH"):
        return f"{condition}_k{k:g}"
    raise ValueError(f"unknown condition {condition!r}; expected one of {CONDITIONS}")


def build_world(condition: str, k: float, patches: PatchConfig) -> WorldConfig:
    """The WorldConfig of one BRIEF-002 condition (validated)."""
    base = default_world()
    if condition == "BASE":
        return base
    if condition == "DEP":
        return with_depletion(base, k)
    if condition == "DEP_PATCH":
        if not patches.enabled:
            raise ValueError("DEP_PATCH needs n_patches >= 1")
        return with_patches(with_depletion(base, k), patches)
    raise ValueError(f"unknown condition {condition!r}; expected one of {CONDITIONS}")


def supply_check(world: WorldConfig, tolerance: float = SUPPLY_TOLERANCE) -> dict:
    """Compare the nominal supply rate of every biome of ``world`` with BASE (rounded item counts).

    Raises RuntimeError if any biome differs by more than ``tolerance`` (relative).
    Returns a JSON-serialisable dict for metadata.json.
    """
    base_rates = supply_rates(default_world())
    rates = supply_rates(world)
    rel = {name: (rates[name] - base_rates[name]) / base_rates[name] for name in base_rates}
    worst = max(abs(v) for v in rel.values())
    if worst > tolerance:
        raise RuntimeError(f"supply check failed: relative differences {rel} exceed {tolerance:.1%}")
    return {
        "formula": "items (rounded) x energy per item / regrowth time, per biome, energy per simulated s",
        "base": base_rates, "this_world": rates, "relative_difference": rel,
        "tolerance": tolerance, "passed": True,
        "food_item_counts": food_item_counts(world),
    }


def brief002_metadata(condition: str, k: float, patches: PatchConfig, world: WorldConfig) -> dict:
    """Extra metadata for one run: condition parameters, supply calculation, pilot flag."""
    return {
        "brief002": {
            "condition": condition,
            "depletion_k": 1.0 if condition == "BASE" else k,
            "patches": asdict(world.patches),
            "patches_enabled": world.patches.enabled,
            "supply_check": supply_check(world),
            "note": ("k and patch parameters (n_patches, radius, speed, contrast, turn_sigma) were chosen "
                     "in the Step A pilot (3 seeds); they are pilot choices until the user approves them."),
        }
    }


# --------------------------------------------------------------------------- #
# Batch
# --------------------------------------------------------------------------- #


def run_batch(seeds: Sequence[int], conditions: Sequence[str], duration: float, out_root: Path, k: float,
              patches: PatchConfig, allow_dirty: bool, log: Callable[[str], None] = print) -> Dict[str, List[str]]:
    """Run every (seed, condition), skipping completed runs (same rules as BRIEF-001)."""
    worlds = {c: build_world(c, k, patches) for c in conditions}   # validates everything before running
    git = base_runner.git_info()
    if git["dirty"]:
        if not allow_dirty:
            raise RuntimeError("git working tree is dirty. Commit first, or pass --allow-dirty (recorded).\n"
                               f"git status --porcelain:\n{git['status_porcelain']}")
        log("WARNING: git working tree is DIRTY; recorded in every metadata.json.")
    out_root.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, List[str]] = {"ran": [], "skipped": [], "failed": []}
    for seed in seeds:
        for condition in conditions:
            label = run_label(condition, k)
            name = base_runner.run_dir_name(label, seed)
            meta = base_runner.read_metadata(out_root / name)
            if meta is not None and meta.get("status") == base_runner.STATUS_COMPLETE:
                if meta.get("duration") != duration:
                    raise RuntimeError(f"{name} is complete with duration {meta.get('duration')} s, but "
                                       f"{duration} s was requested. Use another --out folder.")
                log(f"{name}: already complete, skipped")
                summary["skipped"].append(name)
                continue
            world = worlds[condition]
            log(f"{name}: running {duration:.0f} simulated s ({len(world.biomes)} biomes, "
                f"{sum(food_item_counts(world).values())} food items, patches={world.patches.n_patches})")
            try:
                base_runner.run_one(label, seed, duration, out_root, git, allow_dirty, log, world=world,
                                    extra_metadata=brief002_metadata(condition, k, patches, world),
                                    brief="BRIEF-002")
            except base_runner.NumericalFailure as exc:
                log(f"FAILED: {exc}")
                summary["failed"].append(name)
                continue
            summary["ran"].append(name)
    log(f"batch done: ran {len(summary['ran'])}, skipped {len(summary['skipped'])}, failed {len(summary['failed'])}")
    if summary["failed"]:
        raise RuntimeError(f"runs failed numerically: {summary['failed']}")
    return summary


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    d = PatchConfig()
    parser = argparse.ArgumentParser(description="BRIEF-002 runner: BASE / DEP / DEP_PATCH, paired seeds, headless.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION, help="simulated seconds per run")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--k", type=float, default=DEFAULT_K, help="local depletion factor (DEP, DEP_PATCH)")
    parser.add_argument("--n-patches", type=int, default=3, help="patches per biome (DEP_PATCH)")
    parser.add_argument("--radius", type=float, default=d.radius, help="patch radius, px")
    parser.add_argument("--speed", type=float, default=d.speed, help="patch drift speed, px/s")
    parser.add_argument("--contrast", type=float, default=d.contrast, help="regrowth speed inside/outside")
    parser.add_argument("--turn-sigma", type=float, default=d.turn_sigma, help="heading noise, rad/sqrt(s)")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds) or any(s < 0 for s in args.seeds):
        parser.error("--seeds must be unique and >= 0")
    if not (math.isfinite(args.duration) and args.duration > 0):
        parser.error("--duration must be > 0")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    patches = PatchConfig(n_patches=args.n_patches, radius=args.radius, speed=args.speed,
                          contrast=args.contrast, turn_sigma=args.turn_sigma)
    run_batch(args.seeds, args.conditions, args.duration, args.out, args.k, patches, args.allow_dirty)
    return 0


if __name__ == "__main__":
    sys.exit(main())
