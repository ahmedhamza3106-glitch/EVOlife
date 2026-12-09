"""Tests for the BRIEF-001 infrastructure: control world, NaN guard, measures, runner, analysis.

Run with:  venv\\Scripts\\python.exe -m pytest -q src/test_brief001.py
"""

from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parent
TOOLS = SRC.parent / "tools"
for p in (SRC, TOOLS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import analytics  # noqa: E402
import brief001_analysis as analysis  # noqa: E402
import brief001_runner as runner  # noqa: E402
from engine import (CONTROL_BIOME_NAMES, CONTROL_FOOD_NAME, Engine, control_world,  # noqa: E402
                    control_world_derivation, default_world, food_item_counts)
from evolution import NAN_CHECK_EVERY, Ecosystem, EcosystemConfig  # noqa: E402

# --------------------------------------------------------------------------- #
# Control world
# --------------------------------------------------------------------------- #


def _supply_rate(world) -> float:
    """Area-weighted nominal supply rate (energy per Mpx per s); quadrants are equal here."""
    return float(np.mean([b.food_per_megapixel * b.food.energy / b.food.regrow_time for b in world.biomes]))


def test_control_world_expected_values() -> None:
    ctrl = control_world()
    b = ctrl.biomes[0]
    assert b.food_per_megapixel == pytest.approx(102.5, abs=1e-12)
    assert b.food.regrow_time == pytest.approx(27.75, abs=1e-12)
    assert b.food.radius == pytest.approx(10.0, abs=1e-12)
    assert b.drag_tangent == pytest.approx(0.01625, abs=1e-12)
    assert b.drag_tangent * b.drag_ratio == pytest.approx(0.45, abs=1e-12)
    assert b.drag_ratio == pytest.approx(0.45 / 0.01625, abs=1e-9)
    assert b.drag_quadratic == 0.0
    assert b.food.energy == pytest.approx(118.0 * 27.75 / 102.5, abs=1e-12)
    assert _supply_rate(ctrl) == pytest.approx(_supply_rate(default_world()), abs=1e-9)
    assert _supply_rate(default_world()) == pytest.approx(118.0, abs=1e-9)


def test_control_world_names_copies_and_geometry() -> None:
    base = default_world()
    ctrl = control_world(base)
    names = [b.name for b in ctrl.biomes]
    assert tuple(names) == CONTROL_BIOME_NAMES and len(set(names)) == 4
    first = ctrl.biomes[0]
    for b in ctrl.biomes[1:]:
        assert replace(b, name=first.name) == first          # identical except the name
    assert all(b.food.name == CONTROL_FOOD_NAME for b in ctrl.biomes)
    assert (ctrl.width, ctrl.height, ctrl.energy) == (base.width, base.height, base.energy)
    # biome_index order: 0 = TL, 1 = TR, 2 = BL, 3 = BR
    e = Engine(ctrl, seed=0)
    assert e.biome_at(10, 10).name == "Control_TL"
    assert e.biome_at(e.width - 10, 10).name == "Control_TR"
    assert e.biome_at(10, e.height - 10).name == "Control_BL"
    assert e.biome_at(e.width - 10, e.height - 10).name == "Control_BR"
    assert len(e.food_x) == 368 == sum(food_item_counts(ctrl).values())
    assert len(Engine(base, seed=0).food_x) == 369 == sum(food_item_counts(base).values())


def test_control_world_leaves_base_untouched() -> None:
    base = default_world()
    before = repr(base)
    control_world(base)
    control_world_derivation(base)
    assert repr(base) == before == repr(default_world())


def test_control_world_derivation_contents() -> None:
    d = control_world_derivation()
    assert d["weights"] == {"Pond": 0.25, "Meadow": 0.25, "Mud": 0.25, "Ice": 0.25}
    assert d["parameters"]["supply_rate"]["result"] == pytest.approx(118.0, abs=1e-9)
    assert d["food_item_counts"]["control_total"] == 368
    assert d["food_item_counts"]["base_total"] == 369


def test_control_world_rejects_invalid_input() -> None:
    base = default_world()
    with pytest.raises(ValueError):
        control_world(replace(base, biomes=()))
    bad_density = replace(base, biomes=(replace(base.biomes[0], food_per_megapixel=0.0),) + base.biomes[1:])
    with pytest.raises(ValueError):
        control_world(bad_density)
    bad_regrow = replace(base, biomes=(replace(base.biomes[0], food=replace(base.biomes[0].food, regrow_time=-1.0)),)
                         + base.biomes[1:])
    with pytest.raises(ValueError):
        control_world(bad_regrow)


def test_founders_are_paired_across_conditions() -> None:
    het = Ecosystem(default_world(), seed=3)
    ctrl = Ecosystem(control_world(), seed=3)
    founders = EcosystemConfig().founders
    for cid in range(1, founders + 1):
        a, b = het.records[cid], ctrl.records[cid]
        assert np.array_equal(a.genes, b.genes)
        assert a.birth_pos == b.birth_pos


# --------------------------------------------------------------------------- #
# NaN guard
# --------------------------------------------------------------------------- #


def test_nan_creature_is_removed_and_counted() -> None:
    eco = Ecosystem(default_world(), seed=3)
    victim = eco.living[0]
    victim.bodies[0].velocity = (float("nan"), 0.0)
    assert not victim.is_numerically_valid()
    others = [c for c in eco.living if c is not victim]
    assert all(c.is_numerically_valid() for c in others)
    for _ in range(NAN_CHECK_EVERY):
        eco.step()
    assert victim.id not in eco.creatures
    assert eco.counters["deaths_numerical_error"] == 1
    rec = eco.records[victim.id]
    assert rec.death_cause == "numerical_error"
    assert rec.death_biome == "unknown"
    assert len(eco.numerical_events) == 1 and eco.numerical_events[0]["id"] == victim.id
    assert all(c.is_numerically_valid() for c in eco.living)


def test_numerical_failure_threshold() -> None:
    assert runner.numerical_failure(0, 40, 0) is False
    assert runner.numerical_failure(1, 40, 60) is False      # 1 == 0.01 * 100: not MORE than 1%
    assert runner.numerical_failure(2, 40, 60) is True
    assert runner.numerical_failure(1, 40, 0) is True        # 1 > 0.4
    with pytest.raises(ValueError):
        runner.numerical_failure(-1, 40, 0)


# --------------------------------------------------------------------------- #
# Measures
# --------------------------------------------------------------------------- #


def test_population_measures() -> None:
    classes = ["generalist", "limbs", "limbs", "power"]
    shares = analytics.class_shares(classes)
    assert shares["share_limbs"] == 0.5 and shares["share_generalist"] == 0.25
    assert sum(shares.values()) == pytest.approx(1.0)
    assert analytics.single_segment_share([1, 1, 3, 4]) == 0.5
    assert analytics.mean_limb_count([1, 3]) == 1.0
    mean, _std = analytics.baseline()
    z = analytics.trait_z_means([mean, mean])
    assert all(abs(v) < 1e-9 for v in z.values())
    empty = analytics.population_measures([], [], [])
    assert all(math.isnan(v) for v in empty.values())
    with pytest.raises(ValueError):
        analytics.class_shares(["nonsense"])


# --------------------------------------------------------------------------- #
# Runner: determinism and resume
# --------------------------------------------------------------------------- #

TINY_ARGS = ["--seeds", "1", "--conditions", "HET", "--duration", "20", "--allow-dirty"]


def test_runner_is_deterministic_and_resumable(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    out_a, out_b = tmp_path / "a", tmp_path / "b"
    assert runner.main(TINY_ARGS + ["--out", str(out_a)]) == 0
    assert runner.main(TINY_ARGS + ["--out", str(out_b)]) == 0
    for name in ("timeseries.csv", "records.csv"):
        assert (out_a / "HET_seed01" / name).read_bytes() == (out_b / "HET_seed01" / name).read_bytes()
    meta = runner.read_metadata(out_a / "HET_seed01")
    assert meta["status"] == "complete" and meta["seed"] == 1 and meta["condition"] == "HET"
    ts = pd.read_csv(out_a / "HET_seed01" / "timeseries.csv")
    for col in ("mean_limb_count", "single_segment_share", "share_generalist", "z_limbs", "at_cap", "pop_Pond"):
        assert col in ts.columns
    rec = pd.read_csv(out_a / "HET_seed01" / "records.csv")
    assert {"lifespan", "censored"} <= set(rec.columns)

    capsys.readouterr()
    stamp = (out_a / "HET_seed01" / "metadata.json").stat().st_mtime_ns
    assert runner.main(TINY_ARGS + ["--out", str(out_a)]) == 0
    assert "already complete, skipped" in capsys.readouterr().out
    assert (out_a / "HET_seed01" / "metadata.json").stat().st_mtime_ns == stamp


# --------------------------------------------------------------------------- #
# Analysis statistics
# --------------------------------------------------------------------------- #


def test_sign_flip_known_values() -> None:
    assert analysis.sign_flip_test([1.0, 2.0, 3.0]) == pytest.approx(2 / 8)
    assert analysis.sign_flip_test([1.0] * 5) == pytest.approx(2 / 32)
    assert analysis.sign_flip_test([1.0, -1.0]) == pytest.approx(1.0)
    assert math.isnan(analysis.sign_flip_test([]))


def test_cliffs_delta_known_values() -> None:
    assert analysis.cliffs_delta([4, 5], [1, 2]) == 1.0
    assert analysis.cliffs_delta([1, 2], [4, 5]) == -1.0
    assert analysis.cliffs_delta([1, 2, 3], [2]) == 0.0
    assert analysis.cliffs_delta([1, 2, 3], [1, 2, 3]) == 0.0
    lo, hi = analysis.bootstrap_cliffs_ci([4, 5, 6], [1, 2, 3], resamples=200)
    assert lo == hi == 1.0


def test_fisher_exact_known_values() -> None:
    assert analysis.fisher_exact_two_sided(3, 1, 1, 3) == pytest.approx(34 / 70)   # tea-tasting example
    assert analysis.fisher_exact_two_sided(10, 0, 0, 10) == pytest.approx(2 / math.comb(20, 10))
    assert analysis.fisher_exact_two_sided(0, 10, 0, 10) == pytest.approx(1.0)


def test_vector_permutation_test() -> None:
    x = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    y = np.array([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
    dist, p = analysis.paired_vector_permutation_test(x, y)
    assert dist == pytest.approx(math.sqrt(2.0))
    assert p == pytest.approx(2 / 8)


def _ts(times, pops, limbs) -> pd.DataFrame:
    return pd.DataFrame({"row_kind": "snapshot", "time": times, "population": pops, "mean_limb_count": limbs,
                         "single_segment_share": 0.5, **{c: 1 / 6 for c in analysis.SHARE_COLUMNS}})


def test_window_uses_last_20_percent() -> None:
    ts = _ts([0, 50, 79, 80, 90, 100], [5] * 6, [9, 9, 9, 1, 2, 3])
    s = analysis.window_summary(ts, 100.0, None)
    assert s["n_window_snapshots"] == 3 and s["mean_limb_count"] == pytest.approx(2.0)
    assert s["primary_missing"] is False and s["extinct"] is False


def test_window_missing_on_extinction() -> None:
    early = _ts([0, 50, 60], [5, 3, 0], [1, 1, float("nan")])
    s = analysis.window_summary(early, 100.0, 60.0)
    assert s["primary_missing"] is True and s["extinct"] is True and math.isnan(s["mean_limb_count"])
    late = _ts([0, 80, 85, 90], [5, 4, 2, 0], [1, 2, 4, float("nan")])
    s = analysis.window_summary(late, 100.0, 90.0)   # extinct inside the window: living snapshots are used
    assert s["primary_missing"] is False and s["extinct"] is True
    assert s["mean_limb_count"] == pytest.approx(3.0)


def test_paired_arrays_drop_only_incomplete_pairs() -> None:
    summary = pd.DataFrame({
        "condition": ["HET", "CTRL", "HET", "CTRL", "HET"],
        "seed": [1, 1, 2, 2, 3],
        "mean_limb_count": [2.0, 1.0, float("nan"), 1.5, 3.0],
    })
    seeds, h, c = analysis.paired_arrays(summary, ["mean_limb_count"])
    assert seeds == [1] and h[0, 0] == 2.0 and c[0, 0] == 1.0
