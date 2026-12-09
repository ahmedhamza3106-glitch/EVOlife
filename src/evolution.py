"""evolution.py - how a population lives, reproduces and dies.

There is NO fitness function and no one chooses who reproduces. The rules are the ones of
nature, and selection is a consequence of them:

  * creatures that cannot find enough food starve and die;
  * creatures that are mature and well fed reproduce on their own;
  * offspring are genetic copies of the parent with mutations;
  * the number of offspring (1 to 5) is itself a gene, limited by the parent's energy:
    more offspring means less energy for each one.

Environments that reward different things (see engine.py) therefore select different
body plans, and lineages that keep finding food keep existing.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import analytics
from creature import Creature, estimate_mass
from engine import Engine, WorldConfig
from genome import (DEFAULT_MUTATION_RATE, DEFAULT_MUTATION_SIGMA, DEFAULT_RESET_RATE, Genome)

# How often (in physics steps) every creature is checked for NaN/inf physics state (dimensionless).
# Reason: the check reads 4 pymunk properties per body and cost ~15% of a physics step when done every
# step. Checking every 4th step (1/30 s) is safe because creatures cannot touch each other and the
# engine's food lookup skips non-finite positions; the check is ALSO forced right before every
# reproduction check and snapshot, so a broken creature never reaches reproduction or the logs.
NAN_CHECK_EVERY: int = 4


@dataclass(frozen=True)
class EcosystemConfig:
    founders: int = 40
    max_population: int = 120
    max_age: float = 400.0           # seconds of life before death from old age
    corpse_time: float = 6.0         # a starved body lingers this long before disappearing

    maturity_age: float = 15.0       # seconds before a creature can reproduce
    reproduction_interval: float = 0.5   # how often (s) we check who can reproduce
    energy_threshold: float = 0.65   # energy fraction needed to reproduce
    reserve_fraction: float = 0.25   # a parent never spends below this fraction of its capacity
    cooldown: float = 20.0           # seconds between two litters of one creature
    birth_energy_fraction: float = 0.5   # a newborn starts with this fraction of ITS capacity
    birth_overhead: float = 0.25     # extra energy lost by the parent per child (cost of reproduction)
    spawn_distance: Tuple[float, float] = (30.0, 80.0)   # where children appear around the parent

    mutation_rate: float = DEFAULT_MUTATION_RATE
    mutation_sigma: float = DEFAULT_MUTATION_SIGMA
    reset_rate: float = DEFAULT_RESET_RATE
    snapshot_interval: float = 5.0


@dataclass
class LifeRecord:
    """The life history of one creature (kept after death, for analysis)."""

    id: int
    parent: Optional[int]
    founder_id: int                   # the founder this creature descends from (its "lineage")
    generation: int
    birth_time: float
    birth_pos: Tuple[float, float]
    birth_biome: str
    genes: np.ndarray
    traits: np.ndarray
    trait_class: str
    specialization: float
    clutch: int
    offspring: int = 0
    death_time: Optional[float] = None
    death_cause: Optional[str] = None
    death_biome: Optional[str] = None
    energy_gained: float = 0.0
    energy_spent: float = 0.0
    path_length: float = 0.0
    net_displacement: float = 0.0
    average_speed: float = 0.0
    moving_time: float = 0.0
    stationary_time: float = 0.0
    movement_activity: float = 0.0
    diet: Dict[str, float] = field(default_factory=dict)


class Ecosystem:
    """An engine plus the population living in it."""

    def __init__(self, world: Optional[WorldConfig] = None, config: Optional[EcosystemConfig] = None,
                 seed: int = 0) -> None:
        self.cfg = config or EcosystemConfig()
        # Independent random streams for the world's food and for the population.
        world_seed, life_seed = np.random.SeedSequence(seed).spawn(2)
        self.rng = np.random.default_rng(life_seed)
        self.engine = Engine(world, seed=int(world_seed.generate_state(1)[0]))
        self.mutation_scale: float = 1.0   # live multiplier on the mutation rates (viewer keys M / N)

        self.records: Dict[int, LifeRecord] = {}
        self.creatures: Dict[int, Creature] = {}   # living creatures and bodies not yet removed
        self._last_litter: Dict[int, float] = {}
        self._remove_at: Dict[int, float] = {}
        self._next_id = 1
        self._next_check = self.cfg.reproduction_interval
        self._next_snapshot = 0.0
        self._step_count = 0   # physics steps taken by this ecosystem (schedules the NaN check)
        self.counters = {"births": 0, "deaths_starvation": 0, "deaths_old_age": 0,
                         "deaths_numerical_error": 0}
        self.history: List[dict] = []
        self.numerical_events: List[dict] = []   # NaN/inf removals (see _remove_numerically_invalid)
        self.time = 0.0

        for _ in range(self.cfg.founders):
            self._spawn(Genome.random(self.rng), None, 0, self._random_position(), None)
        self._snapshot()

    # -- population ----------------------------------------------------------- #

    def _random_position(self) -> Tuple[float, float]:
        e = self.engine
        return float(self.rng.uniform(150, e.width - 150)), float(self.rng.uniform(150, e.height - 150))

    def _spawn(self, genome: Genome, parent: Optional[int], generation: int, position: Tuple[float, float],
               energy: Optional[float]) -> Creature:
        creature = Creature(genome, self._next_id, self.engine.config.energy)
        self._next_id += 1
        self.engine.add_creature(creature, position, float(self.rng.uniform(0, 2 * math.pi)))
        if energy is not None:
            creature.set_energy(energy)
        vector = analytics.trait_vector(creature.specs)
        trait_class, strength = analytics.classify(vector)
        founder = creature.id if parent is None else self.records[parent].founder_id
        self.records[creature.id] = LifeRecord(
            id=creature.id, parent=parent, founder_id=founder, generation=generation,
            birth_time=self.time, birth_pos=position, birth_biome=self.engine.biome_at(*position).name,
            genes=genome.genes.copy(), traits=vector, trait_class=trait_class, specialization=strength,
            clutch=genome.clutch_size,
        )
        self.creatures[creature.id] = creature
        return creature

    @property
    def living(self) -> List[Creature]:
        return [c for c in self.creatures.values() if c.alive]

    @property
    def population(self) -> int:
        return sum(1 for c in self.creatures.values() if c.alive)

    @property
    def extinct(self) -> bool:
        return self.population == 0

    # -- time ------------------------------------------------------------------ #

    def step(self) -> None:
        self.engine.step()
        self.time = self.engine.time
        self._step_count += 1
        if (self._step_count % NAN_CHECK_EVERY == 0 or self.time >= self._next_check
                or self.time >= self._next_snapshot):
            self._remove_numerically_invalid()
        self._handle_deaths()
        if self.time >= self._next_check:
            self._next_check += self.cfg.reproduction_interval
            self._reproduce()
        if self.time >= self._next_snapshot:
            self._next_snapshot += self.cfg.snapshot_interval
            self._snapshot()

    def run(self, seconds: float) -> None:
        end = self.time + seconds
        while self.time < end and not self.extinct:
            self.step()

    # -- death ------------------------------------------------------------------ #

    def _remove_numerically_invalid(self) -> None:
        """Remove every creature whose physics state became NaN/inf (a numerical failure, not biology).

        * A creature whose death is not yet recorded (alive, or starved during this very step) gets
          death cause "numerical_error" and is counted in ``counters["deaths_numerical_error"]``.
        * A lingering corpse (death already recorded as starvation) is removed without being counted
          twice; it is only listed in ``numerical_events``.
        Every case is appended to ``numerical_events`` as a dict (time, id, kind).
        This uses no random numbers, so runs without NaN are bit-for-bit unchanged.
        """
        for creature in list(self.creatures.values()):
            if creature.is_numerically_valid():
                continue
            rec = self.records[creature.id]
            if rec.death_time is None:
                self._record_death(creature, "numerical_error")
                kind = "alive" if creature.alive else "just_starved"
            else:
                kind = "corpse"
            self.numerical_events.append({"time": self.time, "id": creature.id, "kind": kind})
            self._remove(creature)

    def _handle_deaths(self) -> None:
        for creature in list(self.creatures.values()):
            rec = self.records[creature.id]
            if creature.alive:
                if creature.age >= self.cfg.max_age:
                    self._record_death(creature, "old_age")
                    self._remove(creature)
            elif rec.death_time is None:        # just starved: the body lingers for a moment
                self._record_death(creature, "starvation")
                self._remove_at[creature.id] = self.time + self.cfg.corpse_time
            elif self.time >= self._remove_at[creature.id]:
                self._remove(creature)

    def _record_death(self, creature: Creature, cause: str) -> None:
        rec = self.records[creature.id]
        rec.death_time, rec.death_cause = self.time, cause
        x, y = creature.position
        if math.isfinite(x) and math.isfinite(y):
            rec.death_biome = self.engine.biome_at(x, y).name
        else:
            rec.death_biome = "unknown"   # position destroyed by a numerical failure
        rec.energy_gained, rec.energy_spent = creature.energy_gained, creature.energy_spent
        rec.path_length, rec.diet = creature.path_length, dict(creature.diet)
        rec.net_displacement = creature.net_displacement
        rec.average_speed = creature.average_speed
        rec.moving_time = creature.moving_time
        rec.stationary_time = creature.stationary_time
        rec.movement_activity = creature.movement_activity
        self.counters[f"deaths_{cause}"] += 1

    def _remove(self, creature: Creature) -> None:
        self.engine.remove_creature(creature)
        del self.creatures[creature.id]
        self._remove_at.pop(creature.id, None)

    # -- reproduction (asexual) --------------------------------------------------- #

    def _reproduce(self) -> None:
        cfg, energy_cfg = self.cfg, self.engine.config.energy
        living = self.living
        room = cfg.max_population - len(living)
        if room <= 0:
            return
        ready = [c for c in living
                 if c.age >= cfg.maturity_age
                 and self.time - self._last_litter.get(c.id, -math.inf) >= cfg.cooldown
                 and c.energy_fraction >= cfg.energy_threshold]
        for index in self.rng.permutation(len(ready)):
            parent = ready[int(index)]
            surplus = parent.energy - cfg.reserve_fraction * parent.energy_capacity
            scale = self.mutation_scale
            litter: List[Tuple[Genome, float, float]] = []   # (genome, newborn energy, total cost)
            for _ in range(parent.genome.clutch_size):
                child = parent.genome.mutate(self.rng, cfg.mutation_rate * scale, cfg.mutation_sigma,
                                             cfg.reset_rate * scale)
                capacity = energy_cfg.capacity_per_mass * estimate_mass(child)
                newborn_energy = cfg.birth_energy_fraction * capacity
                cost = newborn_energy * (1.0 + cfg.birth_overhead)
                if cost > surplus or len(litter) >= room:
                    break           # not enough energy (or room) for one more: the litter stops here
                surplus -= cost
                litter.append((child, newborn_energy, cost))
            if not litter:
                continue
            parent.pay_energy(sum(cost for _, _, cost in litter))
            parent.offspring += len(litter)
            rec = self.records[parent.id]
            rec.offspring += len(litter)
            self._last_litter[parent.id] = self.time
            for genome, newborn_energy, _ in litter:
                self._spawn(genome, parent.id, rec.generation + 1, self._near(parent.position), newborn_energy)
                self.counters["births"] += 1
            room -= len(litter)
            if room <= 0:
                return

    def _near(self, position: Tuple[float, float]) -> Tuple[float, float]:
        """A spot around ``position`` where a newborn can appear (kept inside the arena)."""
        low, high = self.cfg.spawn_distance
        distance, angle = self.rng.uniform(low, high), self.rng.uniform(0, 2 * math.pi)
        x = min(max(position[0] + distance * math.cos(angle), 40.0), self.engine.width - 40.0)
        y = min(max(position[1] + distance * math.sin(angle), 40.0), self.engine.height - 40.0)
        return x, y

    # -- observation ---------------------------------------------------------------- #

    def _snapshot(self) -> None:
        alive = self.living
        snap = {"time": self.time, "population": len(alive), **self.counters}
        if alive:
            ids = [c.id for c in alive]
            snap["mean_limbs"] = float(np.mean([c.segment_count - 1 for c in alive]))
            snap["mean_generation"] = float(np.mean([self.records[i].generation for i in ids]))
            snap["mean_energy"] = float(np.mean([c.energy_fraction for c in alive]))
            snap["mean_clutch"] = float(np.mean([self.records[i].clutch for i in ids]))
            snap["mean_speed"] = float(np.mean([c.speed for c in alive]))
            snap["mean_path_length"] = float(np.mean([c.path_length for c in alive]))
            snap["mean_net_displacement"] = float(np.mean([c.net_displacement for c in alive]))
            snap["mean_average_speed"] = float(np.mean([c.average_speed for c in alive]))
            snap["moving_fraction"] = float(np.mean([c.moving_fraction for c in alive]))
            snap["stationary_fraction"] = float(np.mean([c.stationary_fraction for c in alive]))
            snap["stationary_count"] = sum(1 for c in alive if c.speed < 1.0)
            for key in analytics.CLASSES:
                snap[f"class_{key}"] = sum(1 for i in ids if self.records[i].trait_class == key)
            for biome in self.engine.config.biomes:
                biome_creatures = [c for c in alive if self.engine.biome_at(*c.position).name == biome.name]
                snap[f"pop_{biome.name}"] = len(biome_creatures)
                if biome_creatures:
                    snap[f"speed_{biome.name}"] = float(np.mean([c.speed for c in biome_creatures]))
                    snap[f"path_{biome.name}"] = float(np.mean([c.path_length for c in biome_creatures]))
        self.history.append(snap)

    def history_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.history)

    def records_frame(self) -> pd.DataFrame:
        rows = []
        for rec in self.records.values():
            d = asdict(rec)
            for key in ("genes", "traits"):
                d.pop(key)
            d["birth_pos"] = f"{rec.birth_pos[0]:.0f},{rec.birth_pos[1]:.0f}"
            for kind, amount in rec.diet.items():
                d[f"diet_{kind}"] = amount
            rows.append(d)
        return pd.DataFrame(rows)

    def scorecard(self) -> Dict[str, List[Tuple[str, str]]]:
        return analytics.scorecard(self.records, self.creatures, self.time)