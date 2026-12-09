"""engine.py - the world that creatures live in (a top-down arena).

The arena is a rectangle split into four BIOMES (a 2x2 grid). Each biome differs in two ways,
and these differences are the "rewards" the environment offers:

  1. the MEDIUM: how sticky it is and how strongly it favours sliding along a body
     (this decides how well different body plans can move there);
  2. the FOOD: what kind of food grows there, how much energy it gives, how densely it is
     scattered and how fast it grows back.

Nothing here scores a creature. Different biomes simply reward different strategies, and the
creatures that get enough food reproduce. That is natural selection, with several niches.

The engine also owns the physics space and advances time in small fixed steps (1/120 s):
physics is only stable and repeatable when time advances in equal, small slices.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pymunk

from creature import CAT_WALL, Creature, EnergyConfig

TIME_STEP: float = 1.0 / 120.0
FOOD_CHECK_EVERY: int = 4       # food pickup is tested every N physics steps (cheaper, still accurate)
HUNGER_LIMIT: float = 0.99      # a creature above this energy fraction does not eat (leaves food for others)
GRID_CELL: float = 100.0        # size of the cells used to find nearby food quickly


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class FoodType:
    name: str
    energy: float          # energy given by one item
    regrow_time: float     # seconds until an eaten item appears again
    radius: float          # pickup radius (a creature eats by touching it)
    color: Tuple[int, int, int]


@dataclass(frozen=True)
class BiomeConfig:
    name: str
    drag_tangent: float    # drag when sliding ALONG a segment (smaller = slipperier)
    drag_ratio: float      # sideways drag = ratio x tangent drag (bigger = easier to swim)
    food: FoodType
    food_per_megapixel: float   # food items per million px^2
    tint: Tuple[int, int, int]  # background colour in the viewer


@dataclass(frozen=True)
class WorldConfig:
    width: float = 2400.0
    height: float = 1500.0
    biomes: Tuple[BiomeConfig, ...] = ()   # four biomes: top-left, top-right, bottom-left, bottom-right
    energy: EnergyConfig = field(default_factory=EnergyConfig)


def default_world() -> WorldConfig:
    """Four niches. Food is dense everywhere (so it is within reach of slow movers) but it differs in
    how fast it grows back and how much energy it gives, and the media differ in stickiness.
    Where food grows back quickly, sitting still pays; where it grows back slowly, moving among
    items pays more."""
    return WorldConfig(
        biomes=(
            # Pond: watery (easy to drift, hard to swim); poor food that regrows fast -> staying put works.
            BiomeConfig("Pond", 0.010, 15.0, FoodType("algae", 8.0, 6.0, 9.0, (96, 190, 120)),
                        120.0, (205, 228, 238)),
            # Meadow: good grip; rich food that regrows slowly -> moving between items pays off.
            BiomeConfig("Meadow", 0.010, 30.0, FoodType("berries", 30.0, 30.0, 10.0, (222, 80, 90)),
                        100.0, (226, 236, 205)),
            # Mud: very sticky; medium food -> strong muscles are needed to move at all.
            BiomeConfig("Mud", 0.040, 30.0, FoodType("roots", 18.0, 15.0, 10.0, (172, 120, 70)),
                        110.0, (222, 208, 190)),
            # Ice: very slippery; huge food that regrows very slowly -> a creature must keep moving.
            BiomeConfig("Ice", 0.005, 30.0, FoodType("crystals", 60.0, 60.0, 11.0, (120, 150, 235)),
                        80.0, (226, 232, 246)),
        )
    )


# --------------------------------------------------------------------------- #
# The engine
# --------------------------------------------------------------------------- #


class Engine:
    """A top-down arena with four biomes, shared renewable food, and creatures."""

    def __init__(self, config: Optional[WorldConfig] = None, seed: int = 0) -> None:
        self.config = config or default_world()
        self.width, self.height = self.config.width, self.config.height
        self.space = pymunk.Space()
        self.space.gravity = (0.0, 0.0)  # seen from above: no gravity
        self.rng = np.random.default_rng(seed)

        self.time: float = 0.0
        self._steps = 0
        self.creatures: List[Creature] = []
        self._reach: Dict[int, float] = {}

        self.food_eaten_by_type: Dict[str, int] = {b.food.name: 0 for b in self.config.biomes}
        self._build_walls()
        self._build_food()

    # -- biomes and medium ---------------------------------------------------- #

    def biome_index(self, x: float, y: float) -> int:
        """Which of the four biomes contains (x, y)? Index = row * 2 + column."""
        col = 0 if x < self.width / 2 else 1
        row = 0 if y < self.height / 2 else 1
        return row * 2 + col

    def biome_at(self, x: float, y: float) -> BiomeConfig:
        return self.config.biomes[self.biome_index(x, y)]

    def biome_rect(self, index: int) -> Tuple[float, float, float, float]:
        """(x0, y0, x1, y1) of a biome."""
        col, row = index % 2, index // 2
        w, h = self.width / 2, self.height / 2
        return col * w, row * h, (col + 1) * w, (row + 1) * h

    def medium(self, x: float, y: float) -> Tuple[float, float]:
        """Drag coefficients (along, across) at a position; used by every creature segment."""
        b = self.config.biomes[self.biome_index(x, y)]
        return b.drag_tangent, b.drag_tangent * b.drag_ratio

    # -- walls ------------------------------------------------------------------ #

    def _build_walls(self) -> None:
        corners = [(0, 0), (self.width, 0), (self.width, self.height), (0, self.height)]
        walls = []
        for a, b in zip(corners, corners[1:] + corners[:1]):
            wall = pymunk.Segment(self.space.static_body, a, b, 10.0)
            wall.friction = 0.4
            wall.elasticity = 0.0
            wall.filter = pymunk.ShapeFilter(categories=CAT_WALL)
            walls.append(wall)
        self.space.add(*walls)

    # -- food ------------------------------------------------------------------- #

    def _build_food(self) -> None:
        """Scatter food items in every biome; remember when each one will be available again."""
        self.food_x: List[float] = []
        self.food_y: List[float] = []
        self.food_biome: List[int] = []
        for index, biome in enumerate(self.config.biomes):
            x0, y0, x1, y1 = self.biome_rect(index)
            area_mpx = (x1 - x0) * (y1 - y0) / 1.0e6
            for _ in range(int(round(biome.food_per_megapixel * area_mpx))):
                self.food_x.append(float(self.rng.uniform(x0 + 40, x1 - 40)))
                self.food_y.append(float(self.rng.uniform(y0 + 40, y1 - 40)))
                self.food_biome.append(index)
        self.food_ready_at: List[float] = [0.0] * len(self.food_x)  # time each item becomes edible
        self._grid: Dict[Tuple[int, int], List[int]] = {}
        for i, (fx, fy) in enumerate(zip(self.food_x, self.food_y)):
            self._grid.setdefault((int(fx // GRID_CELL), int(fy // GRID_CELL)), []).append(i)

    def food_type(self, i: int) -> FoodType:
        return self.config.biomes[self.food_biome[i]].food

    def food_available(self, i: int) -> bool:
        return self.food_ready_at[i] <= self.time

    # -- creatures -------------------------------------------------------------- #

    def add_creature(self, creature: Creature, position: Tuple[float, float], angle: float = 0.0) -> None:
        creature.build(self.space, position, angle, self.medium)
        self.creatures.append(creature)
        self._reach[creature.id] = sum(s.length for s in creature.specs) + 20.0

    def remove_creature(self, creature: Creature) -> None:
        creature.remove()
        self.creatures.remove(creature)
        self._reach.pop(creature.id, None)

    # -- simulation ------------------------------------------------------------- #

    def step(self, dt: float = TIME_STEP) -> None:
        """Advance the world by one step: muscles decide, physics moves things, then creatures eat."""
        for creature in self.creatures:
            creature.step(dt)
        self.space.step(dt)
        self.time += dt
        self._steps += 1
        if self._steps % FOOD_CHECK_EVERY == 0:
            for creature in self.creatures:
                if creature.alive:
                    self._collect_food(creature)

    def _collect_food(self, creature: Creature) -> None:
        if creature.energy_fraction >= HUNGER_LIMIT:
            return
        x, y = creature.position
        reach = self._reach[creature.id]
        for cx in range(int((x - reach) // GRID_CELL), int((x + reach) // GRID_CELL) + 1):
            for cy in range(int((y - reach) // GRID_CELL), int((y + reach) // GRID_CELL) + 1):
                for i in self._grid.get((cx, cy), ()):
                    if self.food_ready_at[i] > self.time:
                        continue
                    fx, fy = self.food_x[i], self.food_y[i]
                    if (fx - x) ** 2 + (fy - y) ** 2 > reach * reach:
                        continue  # clearly too far: skip the exact test
                    food = self.food_type(i)
                    if any(s.point_query((fx, fy)).distance <= food.radius for s in creature.shapes):
                        creature.add_energy(food.energy, food.name)
                        self.food_ready_at[i] = self.time + food.regrow_time
                        self.food_eaten_by_type[food.name] += 1
                        if creature.energy_fraction >= HUNGER_LIMIT:
                            return