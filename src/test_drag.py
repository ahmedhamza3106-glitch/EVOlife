"""Tests for the medium's drag: the linear (viscous) part and the optional quadratic (inertial) part.

Run with:  venv\\Scripts\\python.exe -m pytest -q src/test_drag.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pymunk
import pytest

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from creature import (QUAD_DRAG_SAMPLES, SEGMENT_DENSITY, Creature, _make_drag, quadratic_normal_drag,
                      quadratic_sample_points)
from engine import TIME_STEP, Engine, WorldConfig, default_world, with_quadratic_drag
from genome import Genome

# Golden values recorded with the code BEFORE quadratic drag existed (Engine(default_world(), seed=0),
# one creature from Genome.random(default_rng(seed)) at the centre of Meadow, angle 0, 600 steps).
# Each row: genome seed -> (x, y, angle, vx, vy, angular_velocity, energy).
GOLDEN: dict[int, Tuple[float, ...]] = {
    7: (1774.2046732885321, 365.3193705174401, -0.350597558144377, 19.967747242676786,
        -31.0341407025811, -0.6808966833692645, 35.448632921374674),
    11: (1800.6070615761007, 379.32275496133155, -0.18047242687222606, 41.88215671732215,
         65.5038932494019, -3.1805590095083374, 53.244429019061435),
    23: (1800.0, 375.0, 0.0, 0.0, 0.0, 0.0, 18.823568516111035),
    42: (1794.883101059358, 376.0167663295521, -0.23278053756601175, 3.915809378420649,
         11.328201133734275, 0.6694224667139113, 43.01587662618941),
}
GOLDEN_STEPS: int = 600
GOLDEN_TOL: float = 1e-9

# A lone test rod (px): long and thin, like a limb.
ROD_LENGTH: float = 60.0
ROD_WIDTH: float = 10.0
MEADOW_CT: float = 0.010          # Meadow's tangent drag in default_world
MEADOW_CN: float = 0.010 * 30.0   # Meadow's normal drag in default_world


def run_creature(world: WorldConfig, genome_seed: int, steps: int, engine_seed: int = 0) -> Tuple[float, ...]:
    """One creature alone at the centre of Meadow; returns the torso state after ``steps`` steps."""
    engine = Engine(world, seed=engine_seed)
    creature = Creature(Genome.random(np.random.default_rng(genome_seed)), 1, world.energy)
    x0, y0, x1, y1 = engine.biome_rect(1)
    engine.add_creature(creature, ((x0 + x1) / 2, (y0 + y1) / 2), 0.0)
    for _ in range(steps):
        engine.step()
    b = creature.bodies[0]
    return (b.position.x, b.position.y, b.angle, b.velocity.x, b.velocity.y, b.angular_velocity,
            creature.energy)


def make_rod(c_q: float, velocity=(0.0, 0.0), angular_velocity: float = 0.0,
             angle: float = 0.0) -> Tuple[pymunk.Space, pymunk.Body]:
    """A lone rod (no motors) in a uniform Meadow-like medium with quadratic coefficient ``c_q``."""
    space = pymunk.Space()
    space.gravity = (0.0, 0.0)
    body = pymunk.Body()
    body.position = (0.0, 0.0)
    body.angle = angle
    shape = pymunk.Poly.create_box(body, (ROD_LENGTH, ROD_WIDTH))
    shape.density = SEGMENT_DENSITY
    space.add(body, shape)
    body.velocity_func = _make_drag(ROD_LENGTH, body.mass, body.moment,
                                    lambda x, y: (MEADOW_CT, MEADOW_CN, c_q))
    body.velocity = velocity
    body.angular_velocity = angular_velocity
    return space, body


def across_speed(body: pymunk.Body) -> float:
    ux, uy = body.rotation_vector
    return -body.velocity.x * uy + body.velocity.y * ux


# --------------------------------------------------------------------------- #
# 1. Golden regression: c_q = 0 must reproduce the old behaviour exactly
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("genome_seed", sorted(GOLDEN))
def test_zero_quadratic_drag_matches_golden_trajectory(genome_seed: int) -> None:
    state = run_creature(default_world(), genome_seed, GOLDEN_STEPS)
    for got, expected in zip(state, GOLDEN[genome_seed]):
        assert got == pytest.approx(expected, abs=GOLDEN_TOL, rel=0.0)


def test_explicit_zero_equals_default_world() -> None:
    a = run_creature(default_world(), 7, 240)
    b = run_creature(with_quadratic_drag(default_world(), 0.0), 7, 240)
    assert a == b


# --------------------------------------------------------------------------- #
# 2-4. Lone segment physics
# --------------------------------------------------------------------------- #


def _simulate_rod(c_q: float, steps: int, **kwargs) -> Tuple[List[float], List[float], pymunk.Body]:
    space, body = make_rod(c_q, **kwargs)
    v_n: List[float] = [across_speed(body)]
    omega: List[float] = [body.angular_velocity]
    for _ in range(steps):
        space.step(TIME_STEP)
        v_n.append(across_speed(body))
        omega.append(body.angular_velocity)
    return v_n, omega, body


def test_sideways_motion_decays_faster_with_quadratic_drag() -> None:
    steps = 240  # 2 s
    lin, _, _ = _simulate_rod(0.0, steps, velocity=(0.0, 200.0))
    quad, quad_w, _ = _simulate_rod(0.01, steps, velocity=(0.0, 200.0))
    assert quad[-1] < lin[-1]
    assert all(v > 0.0 for v in quad), "quadratic drag must never reverse the sideways velocity"
    assert all(abs(w) < 1e-9 for w in quad_w), "pure translation of a symmetric rod must not spin it"


def test_spin_decays_faster_with_quadratic_drag() -> None:
    steps = 240
    _, lin, _ = _simulate_rod(0.0, steps, angular_velocity=5.0)
    _, quad, _ = _simulate_rod(0.01, steps, angular_velocity=5.0)
    assert quad[-1] < lin[-1]
    assert all(w > 0.0 for w in quad), "quadratic drag must never reverse the spin"


def test_tangential_motion_is_not_affected_by_quadratic_drag() -> None:
    space_a, a = make_rod(0.0, velocity=(150.0, 0.0))
    space_b, b = make_rod(0.05, velocity=(150.0, 0.0))
    for _ in range(120):
        space_a.step(TIME_STEP)
        space_b.step(TIME_STEP)
    assert b.velocity.x == pytest.approx(a.velocity.x, rel=1e-12)


def test_stability_with_huge_velocity_and_large_coefficient() -> None:
    space, body = make_rod(1.0, velocity=(3000.0, 4000.0), angular_velocity=50.0, angle=0.3)
    speed_prev = math.hypot(*body.velocity)
    omega_prev = abs(body.angular_velocity)
    for _ in range(600):
        space.step(TIME_STEP)
        speed = math.hypot(*body.velocity)
        omega = abs(body.angular_velocity)
        assert math.isfinite(speed) and math.isfinite(omega)
        assert math.isfinite(body.position.x) and math.isfinite(body.position.y)
        assert speed <= speed_prev + 1e-9
        assert omega <= omega_prev + 1e-9
        speed_prev, omega_prev = speed, omega


def test_implicit_step_dissipates_energy_for_any_state() -> None:
    rng = np.random.default_rng(123)
    points = quadratic_sample_points(ROD_LENGTH)
    ds = ROD_LENGTH / QUAD_DRAG_SAMPLES
    mass, moment = 0.6, 200.0
    for _ in range(500):
        v_n, omega = float(rng.normal(0, 500)), float(rng.normal(0, 20))
        c_q, dt = float(rng.uniform(0, 2)), float(rng.uniform(1e-4, 0.5))
        nv, nw = quadratic_normal_drag(v_n, omega, c_q, points, ds, mass, moment, dt)
        assert math.isfinite(nv) and math.isfinite(nw)
        assert mass * nv ** 2 + moment * nw ** 2 <= mass * v_n ** 2 + moment * omega ** 2 + 1e-9


def test_sample_points_are_symmetric_midpoints() -> None:
    pts = quadratic_sample_points(10.0, 5)
    assert pts == pytest.approx((-4.0, -2.0, 0.0, 2.0, 4.0))
    with pytest.raises(ValueError):
        quadratic_sample_points(10.0, 0)


# --------------------------------------------------------------------------- #
# 5. with_quadratic_drag
# --------------------------------------------------------------------------- #


def test_with_quadratic_drag_sets_all_biomes_and_copies() -> None:
    world = default_world()
    assert len(world.biomes) == 4
    assert all(b.drag_quadratic == 0.0 for b in world.biomes)
    new = with_quadratic_drag(world, 0.003)
    assert all(b.drag_quadratic == 0.003 for b in new.biomes)
    assert all(b.drag_quadratic == 0.0 for b in world.biomes), "the original world must be untouched"
    # Everything else is unchanged.
    for old_b, new_b in zip(world.biomes, new.biomes):
        assert (old_b.name, old_b.drag_tangent, old_b.drag_ratio, old_b.food) == \
               (new_b.name, new_b.drag_tangent, new_b.drag_ratio, new_b.food)
    assert (new.width, new.height, new.energy) == (world.width, world.height, world.energy)


@pytest.mark.parametrize("bad", [-0.001, float("nan"), float("inf")])
def test_with_quadratic_drag_rejects_invalid(bad: float) -> None:
    with pytest.raises(ValueError):
        with_quadratic_drag(default_world(), bad)


def test_engine_medium_returns_three_coefficients() -> None:
    engine = Engine(with_quadratic_drag(default_world(), 0.002), seed=0)
    c_t, c_n, c_q = engine.medium(engine.width * 0.75, engine.height * 0.25)  # Meadow
    assert (c_t, c_n, c_q) == pytest.approx((0.010, 0.30, 0.002))


# --------------------------------------------------------------------------- #
# 6. Determinism
# --------------------------------------------------------------------------- #


def test_quadratic_drag_is_deterministic() -> None:
    world = with_quadratic_drag(default_world(), 0.003)
    assert run_creature(world, 11, 300, engine_seed=5) == run_creature(world, 11, 300, engine_seed=5)


def test_quadratic_drag_changes_trajectory() -> None:
    assert run_creature(default_world(), 11, 300) != run_creature(with_quadratic_drag(default_world(), 0.003), 11, 300)


# --------------------------------------------------------------------------- #
# 7. Sign convention: u_i = v_n + omega * x_i must match pymunk's real point velocities
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("angle", [0.0, 0.7, 2.5, -1.9])
def test_point_velocity_sign_convention_matches_pymunk(angle: float) -> None:
    _, body = make_rod(0.0, velocity=(13.0, -7.0), angular_velocity=3.0, angle=angle)
    ux, uy = body.rotation_vector
    v_n = across_speed(body)
    for x in quadratic_sample_points(ROD_LENGTH):
        pv = body.velocity_at_local_point((x, 0.0))     # pymunk's own answer
        normal_speed = -pv.x * uy + pv.y * ux           # same "across" definition as _make_drag
        assert normal_speed == pytest.approx(v_n + body.angular_velocity * x, abs=1e-9)


def test_spinning_rod_tips_move_in_expected_direction() -> None:
    # Rod along +x, positive (counter-clockwise in pymunk's maths frame) spin: the +x tip moves +y.
    _, body = make_rod(0.0, angular_velocity=2.0, angle=0.0)
    tip_plus = body.velocity_at_local_point((ROD_LENGTH / 2, 0.0))
    tip_minus = body.velocity_at_local_point((-ROD_LENGTH / 2, 0.0))
    assert tip_plus.y == pytest.approx(2.0 * ROD_LENGTH / 2)
    assert tip_minus.y == pytest.approx(-2.0 * ROD_LENGTH / 2)
    assert abs(tip_plus.x) < 1e-9


def test_box_length_axis_is_body_x_axis() -> None:
    """_make_segment builds create_box(body, (length, width)): the length lies along body x = rotation_vector."""
    _, body = make_rod(0.0, angle=0.0)
    shape = next(iter(body.shapes))
    xs = [v.x for v in shape.get_vertices()]
    ys = [v.y for v in shape.get_vertices()]
    assert max(xs) - min(xs) == pytest.approx(ROD_LENGTH)
    assert max(ys) - min(ys) == pytest.approx(ROD_WIDTH)
