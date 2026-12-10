"""Tests for BRIEF-002: local depletion (k) and drifting fertile patches.

Run with:  venv\\Scripts\\python.exe -m pytest -q src/test_brief002.py
(headless: set SDL_VIDEODRIVER=dummy for the viewer test)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parent
TOOLS = SRC.parent / "tools"
for p in (SRC, TOOLS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import brief002_runner as runner  # noqa: E402
from engine import (FOOD_CHECK_EVERY, Engine, PatchConfig, default_world, food_item_counts,  # noqa: E402
                    supply_rates, validate_patches, with_depletion, with_patches)
from evolution import Ecosystem  # noqa: E402

PILOT_PATCHES = PatchConfig(n_patches=3, radius=150.0, speed=5.0, contrast=5.0, turn_sigma=0.5)

# Golden hash recorded with the code BEFORE BRIEF-002 (commit e945612): Ecosystem(seed=7), 30 simulated s,
# hashing (id, x, y, energy) of every creature plus every food item's ready time. Any change to the default
# behaviour (k = 1, patches off) breaks this test.
GOLDEN_SEED = 7
GOLDEN_SECONDS = 30.0
GOLDEN_HASH = "2c327950301f273140f19d2fa2e0ac4920cd5230b852a6c4194109277e2e93d2"
GOLDEN_POPULATION = 58
# Floating-point results are deterministic per platform but not identical across platforms (different compilers
# and math libraries inside pymunk/numpy). The hash above was recorded on Linux. The Windows hash below was recorded
# in GitHub Actions (windows-latest, Python 3.14.10, pymunk 7.4.0) on the code AFTER BRIEF-002, so on Windows this
# test guards against future changes to the default behaviour; the "identical to before BRIEF-002" claim itself
# rests on the Linux hash. The population after 30 s (58) is the same on both platforms.
GOLDEN_HASH_BY_PLATFORM = {
    "linux": GOLDEN_HASH,
    "win32": "91e8f96beba5ec19a8465375483cf3e57124089a4d0abcbf590ebdd59391d271",
}


def _state_hash(eco: Ecosystem) -> str:
    h = hashlib.sha256()
    for c in sorted(eco.creatures.values(), key=lambda c: c.id):
        x, y = c.position
        h.update(np.array([c.id, x, y, c.energy], dtype=float).tobytes())
    h.update(np.array(eco.engine.food_ready_at, dtype=float).tobytes())
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Defaults and regression
# --------------------------------------------------------------------------- #


def test_defaults_are_off() -> None:
    assert not PatchConfig().enabled
    assert not default_world().patches.enabled
    assert with_depletion(default_world(), 1.0) == default_world()


def test_default_behaviour_is_bit_identical_to_before_brief002() -> None:
    eco = Ecosystem(seed=GOLDEN_SEED)
    eco.run(GOLDEN_SECONDS)
    assert eco.population == GOLDEN_POPULATION
    expected = GOLDEN_HASH_BY_PLATFORM.get(sys.platform)
    if expected is None:
        pytest.skip(f"no golden hash recorded for platform {sys.platform!r} (only population was checked)")
    assert _state_hash(eco) == expected


# --------------------------------------------------------------------------- #
# Local depletion
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("k", [3.0, 10.0])
def test_depletion_scales_density_and_regrowth_and_keeps_supply(k: float) -> None:
    base = default_world()
    dep = with_depletion(base, k)
    for b0, b1 in zip(base.biomes, dep.biomes):
        assert b1.food_per_megapixel == pytest.approx(b0.food_per_megapixel * k)
        assert b1.food.regrow_time == pytest.approx(b0.food.regrow_time * k)
        assert b1.food.energy == b0.food.energy
        assert (b1.drag_tangent, b1.drag_ratio, b1.drag_quadratic) == (b0.drag_tangent, b0.drag_ratio,
                                                                       b0.drag_quadratic)
    r0, r1 = supply_rates(base), supply_rates(dep)
    for name in r0:
        assert abs(r1[name] - r0[name]) / r0[name] <= 0.01
    assert sum(food_item_counts(dep).values()) == pytest.approx(k * 369, rel=0.01)
    assert repr(base) == repr(default_world())   # input untouched


def test_depletion_validation() -> None:
    for bad in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError):
            with_depletion(default_world(), bad)


# --------------------------------------------------------------------------- #
# Patches: validation, determinism, geometry
# --------------------------------------------------------------------------- #


def test_patch_validation() -> None:
    w = default_world()
    with pytest.raises(ValueError):
        validate_patches(w, PatchConfig(n_patches=3, radius=400.0))    # 800 px > 750 px biome height
    with pytest.raises(ValueError):
        validate_patches(w, PatchConfig(n_patches=3, contrast=0.5))
    with pytest.raises(ValueError):
        validate_patches(w, PatchConfig(n_patches=-1))
    with pytest.raises(ValueError):
        validate_patches(w, PatchConfig(n_patches=3, radius=0.0))
    validate_patches(w, PILOT_PATCHES)


def _patch_path(seed: int, seconds: float) -> np.ndarray:
    e = Engine(with_patches(default_world(), PILOT_PATCHES), seed=seed)
    path = []
    for _ in range(int(seconds / (FOOD_CHECK_EVERY / 120.0))):
        for _ in range(FOOD_CHECK_EVERY):
            e.step()
        path.append(np.stack([e.patch_x.copy(), e.patch_y.copy()]))
    return np.array(path)


def test_patches_are_deterministic_and_seed_dependent() -> None:
    a, b, c = _patch_path(3, 20.0), _patch_path(3, 20.0), _patch_path(4, 20.0)
    assert np.array_equal(a, b)
    assert not np.allclose(a, c)


def test_patches_stay_inside_their_biome_and_move() -> None:
    e = Engine(with_patches(default_world(), replace(PILOT_PATCHES, speed=60.0)), seed=1)
    start = np.stack([e.patch_x.copy(), e.patch_y.copy()])
    r = PILOT_PATCHES.radius
    for _ in range(120 * 120):          # 120 simulated s at 12x pilot speed: many wall bounces
        e.step()
        if e._steps % FOOD_CHECK_EVERY == 0:
            for b in range(4):
                x0, y0, x1, y1 = e.biome_rect(b)
                assert np.all(e.patch_x[b] >= x0 + r - 1e-9) and np.all(e.patch_x[b] <= x1 - r + 1e-9)
                assert np.all(e.patch_y[b] >= y0 + r - 1e-9) and np.all(e.patch_y[b] <= y1 - r + 1e-9)
    moved = np.hypot(e.patch_x - start[0], e.patch_y - start[1])
    assert np.all(moved > 1.0)


def test_patches_do_not_change_food_placement() -> None:
    """The patch RNG is a separate stream: food positions equal those of the patch-free world."""
    w = with_depletion(default_world(), 3.0)
    e0, e1 = Engine(w, seed=11), Engine(with_patches(w, PILOT_PATCHES), seed=11)
    assert e0.food_x == e1.food_x and e0.food_y == e1.food_y


# --------------------------------------------------------------------------- #
# Supply check (BRIEF-002 hard constraint)
# --------------------------------------------------------------------------- #


def test_patch_renormalisation_keeps_instant_supply() -> None:
    w = with_patches(with_depletion(default_world(), 3.0), PILOT_PATCHES)
    e = Engine(w, seed=2)
    expected = supply_rates(w)
    for _ in range(40):
        for _ in range(120):
            e.step()
        now = e.supply_rate_now()
        for name in expected:
            assert now[name] == pytest.approx(expected[name], rel=1e-9)
    speeds = set(np.round(e.food_regrow_speed, 9))
    assert len(speeds) > 1                 # inside and outside really differ


def _regrowth_progress(e: Engine) -> np.ndarray:
    """Fraction (0..1) of its regrowth that every item has completed (1 = ready to eat)."""
    regrow = np.array([e.food_type(i).regrow_time for i in range(len(e.food_x))])
    if e.patches.enabled:
        return np.where(e._waiting, 1.0 - e._remaining / regrow, 1.0)
    left = np.maximum(np.asarray(e.food_ready_at) - e.time, 0.0)
    return 1.0 - left / regrow


def _saturated_supply(world, seconds: float, seed: int = 0) -> dict:
    """Energy per second per biome when every item is eaten the moment it is ready (no creatures).

    Counts finished regrowths inside the window PLUS the change in partial regrowth progress between
    the window's start and end, so that the result does not depend on where the window cuts a cycle.
    """
    e = Engine(world, seed=seed)
    warm = 2 * max(b.food.regrow_time for b in world.biomes)
    energy = np.array([e.food_type(i).energy for i in range(len(e.food_x))])
    biome = np.asarray(e.food_biome)
    got = np.zeros(len(world.biomes))
    progress_start = None
    for _ in range(int(round((warm + seconds) * 120))):
        e.step()
        if e._steps % FOOD_CHECK_EVERY == 0:
            ready = np.flatnonzero(np.asarray(e.food_ready_at) <= e.time)
            for i in ready.tolist():
                e.consume_food(i)
                if progress_start is not None:
                    got[biome[i]] += energy[i]
            if progress_start is None and e.time > warm:
                progress_start = _regrowth_progress(e)
    delta = (_regrowth_progress(e) - progress_start) * energy
    for b in range(len(world.biomes)):
        got[b] += delta[biome == b].sum()
    window = e.time - warm
    return {world.biomes[b].name: got[b] / window for b in range(len(world.biomes))}


@pytest.mark.parametrize("k,patches,seconds", [
    (3.0, PatchConfig(), 1800.0),        # DEP: window = whole number of regrowth cycles in every biome
    (1.0, PILOT_PATCHES, 1800.0),        # patches alone
    (3.0, PILOT_PATCHES, 1800.0),        # DEP_PATCH
])
def test_measured_supply_matches_base_within_one_percent(k: float, patches: PatchConfig, seconds: float) -> None:
    world = with_depletion(default_world(), k)
    if patches.enabled:
        world = with_patches(world, patches)
    measured = _saturated_supply(world, seconds)
    base = supply_rates(default_world())
    for name in base:
        assert abs(measured[name] - base[name]) / base[name] <= 0.01, (name, measured[name], base[name])


# --------------------------------------------------------------------------- #
# Runner and viewer
# --------------------------------------------------------------------------- #


def test_runner_worlds_labels_and_supply_check() -> None:
    assert runner.run_label("BASE", 3) == "BASE"
    assert runner.run_label("DEP", 3.0) == "DEP_k3"
    assert runner.run_label("DEP_PATCH", 2.5) == "DEP_PATCH_k2.5"
    assert runner.build_world("BASE", 3, PILOT_PATCHES) == default_world()
    assert not runner.build_world("DEP", 3, PILOT_PATCHES).patches.enabled
    assert runner.build_world("DEP_PATCH", 3, PILOT_PATCHES).patches == PILOT_PATCHES
    with pytest.raises(ValueError):
        runner.build_world("DEP_PATCH", 3, PatchConfig())
    with pytest.raises(ValueError):
        runner.build_world("NOPE", 3, PILOT_PATCHES)
    assert runner.supply_check(runner.build_world("DEP_PATCH", 10, PILOT_PATCHES))["passed"]
    rich = replace(default_world(), biomes=tuple(replace(b, food=replace(b.food, energy=b.food.energy * 1.1))
                                                 for b in default_world().biomes))
    with pytest.raises(RuntimeError):
        runner.supply_check(rich)


def test_runner_smoke_writes_brief002_metadata(tmp_path: Path) -> None:
    summary = runner.run_batch([5], ["DEP_PATCH"], 3.0, tmp_path, 3.0, PILOT_PATCHES, allow_dirty=True,
                               log=lambda s: None)
    assert summary["ran"] == ["DEP_PATCH_k3_seed05"]
    meta = json.loads((tmp_path / "DEP_PATCH_k3_seed05" / "metadata.json").read_text(encoding="utf-8"))
    assert meta["brief"] == "BRIEF-002" and meta["status"] == "complete"
    assert meta["brief002"]["depletion_k"] == 3.0 and meta["brief002"]["patches_enabled"]
    assert meta["brief002"]["supply_check"]["passed"]
    assert (tmp_path / "DEP_PATCH_k3_seed05" / "timeseries.csv").exists()


def test_viewer_draws_patches_headless() -> None:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import main as viewer_module
    world = viewer_module.build_world_from_args(3.0, 3, 150.0, 5.0, 5.0)
    assert world is not None and world.patches.enabled
    assert viewer_module.build_world_from_args(1.0, 0, 150.0, 5.0, 5.0) is None
    viewer = viewer_module.Viewer(seed=2, size=(1200, 700), headless=True, world=world)
    try:
        before = viewer.screen.copy()
        viewer.draw()
        assert viewer.screen.get_size() == before.get_size()
    finally:
        viewer.shutdown()
