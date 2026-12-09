import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from creature import Creature, MOVEMENT_THRESHOLD
from engine import Engine, TIME_STEP, WorldConfig, default_world
from evolution import Ecosystem, EcosystemConfig
from genome import Genome


def make_creature(creature_id: int = 1, position=(100.0, 100.0), velocity=(0.0, 0.0)) -> tuple[Engine, Creature]:
    engine = Engine(WorldConfig(width=600.0, height=400.0, biomes=default_world().biomes, energy=default_world().energy), seed=1)
    creature = Creature(Genome.default(), creature_id)
    engine.add_creature(creature, position)
    creature._joints = []
    creature.bodies[0].velocity = velocity
    creature._last_position = position
    creature.initial_position = position
    return engine, creature


def test_stationary_creature_accumulates_approximately_zero_path_length():
    _, creature = make_creature(position=(100.0, 100.0), velocity=(0.0, 0.0))
    for _ in range(5):
        creature.step(TIME_STEP)

    assert creature.path_length == pytest.approx(0.0, abs=1e-9)
    assert creature.stationary_time == pytest.approx(5 * TIME_STEP)
    assert creature.moving_time == pytest.approx(0.0)


def test_straight_line_path_length_matches_distance_travelled():
    _, creature = make_creature(position=(0.0, 0.0), velocity=(12.0, 0.0))
    creature.initial_position = (0.0, 0.0)
    creature._last_position = (0.0, 0.0)
    creature.bodies[0].position = (12.0, 0.0)
    creature.step(1.0)

    assert creature.path_length == pytest.approx(12.0)
    assert creature.net_displacement == pytest.approx(12.0)
    assert creature.average_speed == pytest.approx(12.0)


def test_non_straight_path_length_exceeds_net_displacement():
    _, creature = make_creature(position=(0.0, 0.0), velocity=(3.0, 0.0))
    creature.initial_position = (0.0, 0.0)
    creature._last_position = (0.0, 0.0)
    creature.bodies[0].position = (3.0, 0.0)
    creature.step(1.0)

    creature.bodies[0].position = (6.0, 4.0)
    creature.bodies[0].velocity = (3.0, 4.0)
    creature._last_position = (3.0, 0.0)
    creature.step(1.0)

    assert creature.path_length > creature.net_displacement
    assert creature.path_length == pytest.approx(8.0)
    assert creature.net_displacement == pytest.approx(math.hypot(6.0, 4.0))


def test_average_speed_uses_simulation_time_in_seconds():
    _, creature = make_creature(position=(0.0, 0.0), velocity=(10.0, 0.0))
    creature.initial_position = (0.0, 0.0)
    creature._last_position = (0.0, 0.0)
    creature.bodies[0].position = (20.0, 0.0)
    creature.step(2.0)

    assert creature.average_speed == pytest.approx(10.0)
    assert creature.age == pytest.approx(2.0)
    assert creature.path_length == pytest.approx(20.0)


def test_small_velocity_fluctuations_stay_stationary():
    _, creature = make_creature(position=(0.0, 0.0), velocity=(MOVEMENT_THRESHOLD - 0.05, 0.0))
    creature.initial_position = (0.0, 0.0)
    creature._last_position = (0.0, 0.0)
    creature.bodies[0].position = (0.0, 0.0)
    creature.step(TIME_STEP)

    assert creature.speed < MOVEMENT_THRESHOLD
    assert creature.stationary_time == pytest.approx(TIME_STEP)
    assert creature.moving_time == pytest.approx(0.0)


def test_moving_and_stationary_time_are_accumulated_correctly():
    _, creature = make_creature(position=(0.0, 0.0), velocity=(2.0, 0.0))
    creature.initial_position = (0.0, 0.0)
    creature._last_position = (0.0, 0.0)
    creature.bodies[0].position = (2.0, 0.0)
    creature.step(1.0)

    creature.bodies[0].velocity = (0.0, 0.0)
    creature.bodies[0].position = (2.0, 0.0)
    creature.step(0.5)

    assert creature.moving_time == pytest.approx(1.0)
    assert creature.stationary_time == pytest.approx(0.5)
    assert creature.moving_fraction == pytest.approx(2.0 / 3.0)
    assert creature.stationary_fraction == pytest.approx(1.0 / 3.0)


def test_life_record_preserves_final_measurements_on_death():
    ecosystem = Ecosystem(config=EcosystemConfig(founders=0, max_population=10), seed=7)
    creature = ecosystem._spawn(Genome.default(), None, 0, (50.0, 50.0), None)
    creature.path_length = 21.5
    creature.net_displacement = 9.0
    creature.age = 3.0
    creature.moving_time = 2.5
    creature.stationary_time = 1.5
    creature.movement_activity = 8.0
    creature.energy_gained = 10.5
    creature.energy_spent = 4.0
    creature.diet = {"berries": 10.5}

    ecosystem._record_death(creature, "starvation")
    rec = ecosystem.records[creature.id]

    assert rec.path_length == pytest.approx(21.5)
    assert rec.net_displacement == pytest.approx(9.0)
    assert rec.average_speed == pytest.approx(21.5 / 3.0)
    assert rec.moving_time == pytest.approx(2.5)
    assert rec.stationary_time == pytest.approx(1.5)
    assert rec.movement_activity == pytest.approx(8.0)
    assert rec.energy_gained == pytest.approx(10.5)
    assert rec.energy_spent == pytest.approx(4.0)
    assert rec.diet == {"berries": 10.5}


def test_world_snapshot_contains_valid_movement_aggregates():
    ecosystem = Ecosystem(config=EcosystemConfig(founders=0, max_population=10), seed=11)
    creature = ecosystem._spawn(Genome.default(), None, 0, (80.0, 80.0), None)
    creature.path_length = 20.0
    creature.net_displacement = 12.0
    creature.age = 2.0
    creature.moving_time = 2.0
    creature.stationary_time = 1.0
    creature.movement_activity = 5.0
    creature.bodies[0].velocity = (2.0, 0.0)

    ecosystem._snapshot()
    snap = ecosystem.history[-1]

    assert snap["population"] == 1
    assert snap["mean_speed"] == pytest.approx(creature.speed)
    assert snap["mean_path_length"] == pytest.approx(20.0)
    assert snap["mean_net_displacement"] == pytest.approx(12.0)
    assert snap["mean_average_speed"] == pytest.approx(creature.average_speed)
    assert snap["moving_fraction"] == pytest.approx(creature.moving_fraction)
    assert snap["stationary_fraction"] == pytest.approx(creature.stationary_fraction)
    assert snap["stationary_count"] == 0


def test_history_and_records_exports_still_work():
    ecosystem = Ecosystem(config=EcosystemConfig(founders=0, max_population=10), seed=13)
    creature = ecosystem._spawn(Genome.default(), None, 0, (40.0, 40.0), None)
    creature.path_length = 9.0
    creature.net_displacement = 6.0
    creature.age = 2.0
    creature.moving_time = 2.0
    creature.stationary_time = 1.0
    creature.bodies[0].velocity = (2.0, 0.0)
    ecosystem._snapshot()

    history_df = ecosystem.history_frame()
    records_df = ecosystem.records_frame()

    assert not history_df.empty
    assert not records_df.empty
    assert "time" in history_df.columns
    assert "mean_path_length" in history_df.columns
    assert "birth_time" in records_df.columns
    assert "path_length" in records_df.columns


def test_living_measurements_remain_accessible_when_simulation_has_not_recorded_a_death():
    ecosystem = Ecosystem(config=EcosystemConfig(founders=0, max_population=10), seed=17)
    creature = ecosystem._spawn(Genome.default(), None, 0, (60.0, 70.0), None)
    creature.path_length = 18.0
    creature.net_displacement = 6.0
    creature.age = 2.0
    creature.moving_time = 2.0
    creature.stationary_time = 1.0
    creature.bodies[0].velocity = (3.0, 0.0)

    assert ecosystem.creatures[creature.id].path_length == pytest.approx(18.0)
    assert ecosystem.creatures[creature.id].average_speed == pytest.approx(9.0)
    assert ecosystem.records[creature.id].path_length == pytest.approx(0.0)
    assert ecosystem.records[creature.id].average_speed == pytest.approx(0.0)
    assert ecosystem.scorecard()["Explorer (px travelled)"]
