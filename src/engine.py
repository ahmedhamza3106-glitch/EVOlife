"""engine.py - the world that creatures live in (a top-down arena).

The arena is a rectangle split into four BIOMES (a 2x2 grid). Each biome differs in two ways,
and these differences are the "rewards" the environment offers:

  1. the MEDIUM: how sticky it is and how strongly it favours sliding along a body
     (this decides how well different body plans can move there), plus an optional
     water-like quadratic drag (``drag_quadratic``, 0 = off) that lets paddling limbs push;
  2. the FOOD: what kind of food grows there, how much energy it gives, how densely it is
     scattered and how fast it grows back.

Nothing here scores a creature. Different biomes simply reward different strategies, and the
creatures that get enough food reproduce. That is natural selection, with several niches.

The engine also owns the physics space and advances time in small fixed steps (1/120 s):
physics is only stable and repeatable when time advances in equal, small slices.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

import numpy as np
import pymunk

from creature import CAT_WALL, Creature, EnergyConfig

TIME_STEP: float = 1.0 / 120.0
FOOD_CHECK_EVERY: int = 4       # food pickup is tested every N physics steps (cheaper, still accurate)
HUNGER_LIMIT: float = 0.99      # a creature above this energy fraction does not eat (leaves food for others)
GRID_CELL: float = 100.0        # size of the cells used to find nearby food quickly
# Spawn key of the drifting-patch random stream, as a child of SeedSequence(engine seed) (BRIEF-002).
# Reason: patch motion must be repeatable for a seed AND must not draw from the food-placement RNG,
# so that worlds with patches switched off stay bit-identical to the code before patches existed.
PATCH_STREAM_KEY: int = 0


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
    # Quadratic (inertial, water-like) drag. Units: force per unit segment length per (px/s)^2,
    # applied only to motion ACROSS a segment, evaluated at several points along it (so a fast
    # limb tip pushes harder than its base). 0 disables it (purely viscous, honey-like medium).
    # Reason: with purely linear drag, reciprocal one-hinge strokes give no net motion (scallop
    # theorem); inertial drag lets limb strokes produce net thrust. Kept LAST so positional
    # constructors keep working.
    drag_quadratic: float = 0.0


@dataclass(frozen=True)
class PatchConfig:
    """Drifting fertile patches (BRIEF-002). ``n_patches = 0`` switches the whole mechanism off.

    Every biome gets ``n_patches`` circles that drift slowly inside it. Food that has been eaten grows
    back ``contrast`` times faster inside a patch than outside it. The inside/outside speeds are
    re-normalised all the time so that the biome's TOTAL energy supply rate stays exactly the same as
    without patches: patches move food supply around in space and time, they never add or remove any.
    """

    n_patches: int = 0          # patches per biome (count). 0 = off (default, behaviour unchanged)
    radius: float = 150.0       # patch radius (px). Reason: 3 patches cover ~24% of a 1200x750 biome
    speed: float = 5.0          # drift speed (px per simulated s). Reason: a few times faster than a
                                # typical creature (~1 px/s), so a patch passes over a sitter and leaves it
    contrast: float = 5.0       # regrowth speed inside / outside a patch (ratio, >= 1). 1 = no effect
    turn_sigma: float = 0.5     # heading random walk (rad per sqrt(s)). Reason: smooth, wandering paths

    @property
    def enabled(self) -> bool:
        return self.n_patches > 0


@dataclass(frozen=True)
class WorldConfig:
    width: float = 2400.0
    height: float = 1500.0
    biomes: Tuple[BiomeConfig, ...] = ()   # four biomes: top-left, top-right, bottom-left, bottom-right
    energy: EnergyConfig = field(default_factory=EnergyConfig)
    # Drifting fertile patches (BRIEF-002); off by default. Kept LAST so positional constructors work.
    patches: PatchConfig = field(default_factory=PatchConfig)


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


def with_quadratic_drag(world: WorldConfig, c_q: float) -> WorldConfig:
    """Return a NEW world whose biomes all use the same quadratic drag ``c_q``.

    The same value is used everywhere on purpose, so that experiments vary one thing at a time.
    The original ``world`` is not modified (configs are frozen dataclasses).
    """
    c_q = float(c_q)
    if not math.isfinite(c_q) or c_q < 0.0:
        raise ValueError(f"drag_quadratic must be a finite number >= 0, got {c_q!r}")
    return replace(world, biomes=tuple(replace(b, drag_quadratic=c_q) for b in world.biomes))


def with_depletion(world: WorldConfig, k: float) -> WorldConfig:
    """Return a NEW world with LOCAL DEPLETION factor ``k`` (BRIEF-002, condition DEP).

    In every biome the food item density AND the regrowth time are multiplied by ``k``. The energy
    supply rate (density x energy per item / regrowth time) therefore stays the same: there is no
    more and no less food in total, but there is a larger standing stock that renews more slowly in
    any one spot. A creature that sits still only eats what grows back within its reach (unchanged);
    a creature that moves eats the stock it runs into (k times more). ``k = 1`` returns an equal world.
    The original ``world`` is not modified.
    """
    k = float(k)
    if not math.isfinite(k) or k <= 0.0:
        raise ValueError(f"depletion factor k must be a finite number > 0, got {k!r}")
    biomes = tuple(replace(b, food_per_megapixel=b.food_per_megapixel * k,
                           food=replace(b.food, regrow_time=b.food.regrow_time * k)) for b in world.biomes)
    return replace(world, biomes=biomes)


def with_patches(world: WorldConfig, patches: PatchConfig) -> WorldConfig:
    """Return a NEW world that uses ``patches`` (validated). The original is not modified."""
    validate_patches(world, patches)
    return replace(world, patches=patches)


def validate_patches(world: WorldConfig, patches: PatchConfig) -> None:
    """Raise ValueError if ``patches`` cannot work in ``world`` (every patch must fit inside its biome)."""
    if int(patches.n_patches) != patches.n_patches or patches.n_patches < 0:
        raise ValueError(f"n_patches must be a whole number >= 0, got {patches.n_patches!r}")
    for name in ("radius", "speed", "contrast", "turn_sigma"):
        value = getattr(patches, name)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"patch {name} must be a finite number >= 0, got {value!r}")
    if patches.contrast < 1.0:
        raise ValueError(f"patch contrast must be >= 1 (faster inside), got {patches.contrast!r}")
    if not patches.enabled:
        return
    if patches.radius <= 0.0:
        raise ValueError("patch radius must be > 0 when patches are enabled")
    for index in range(len(world.biomes)):
        x0, y0, x1, y1 = biome_rect_for(world.width, world.height, index)
        if 2 * patches.radius >= min(x1 - x0, y1 - y0):
            raise ValueError(f"patch radius {patches.radius} does not fit inside biome {index} "
                             f"({x1 - x0:.0f} x {y1 - y0:.0f} px)")


def supply_rates(world: WorldConfig) -> Dict[str, float]:
    """Nominal energy supply rate of each biome (energy per simulated second, whole biome).

    = number of items (rounded as the engine does) x energy per item / regrowth time. This is the
    rate at which food would come back if every item were eaten the moment it reappeared. Patches do
    not change it (they are re-normalised to keep it), so it depends on density, energy and regrowth.
    """
    counts = food_item_counts(world)
    return {b.name: counts[b.name] * b.food.energy / b.food.regrow_time for b in world.biomes}


# --------------------------------------------------------------------------- #
# Geometry helpers (shared by the Engine and by config-level calculations)
# --------------------------------------------------------------------------- #


def biome_rect_for(width: float, height: float, index: int) -> Tuple[float, float, float, float]:
    """(x0, y0, x1, y1) of biome ``index`` in a ``width`` x ``height`` arena split 2x2.

    Index = row * 2 + column, so 0 = top-left, 1 = top-right, 2 = bottom-left, 3 = bottom-right
    (y grows downwards on screen). Used by ``Engine.biome_rect`` and by ``control_world``.
    """
    if not 0 <= index < 4:
        raise ValueError(f"biome index must be 0..3, got {index}")
    col, row = index % 2, index // 2
    w, h = width / 2, height / 2
    return col * w, row * h, (col + 1) * w, (row + 1) * h


def food_item_counts(world: WorldConfig) -> Dict[str, int]:
    """Number of food items each biome will get (same rounding rule as ``Engine._build_food``).

    Returns {biome name: count}. Pure function of the config: no engine or RNG needed.
    """
    counts: Dict[str, int] = {}
    for index, biome in enumerate(world.biomes):
        x0, y0, x1, y1 = biome_rect_for(world.width, world.height, index)
        area_mpx = (x1 - x0) * (y1 - y0) / 1.0e6
        counts[biome.name] = int(round(biome.food_per_megapixel * area_mpx))
    return counts


# --------------------------------------------------------------------------- #
# The homogeneous CONTROL world (BRIEF-001)
# --------------------------------------------------------------------------- #

# Names of the four identical control quadrants, in biome_index order (0=TL, 1=TR, 2=BL, 3=BR).
# Reason: the names must be unique, otherwise the per-biome columns (pop_<name>) of the
# history snapshot would overwrite each other.
CONTROL_BIOME_NAMES: Tuple[str, str, str, str] = ("Control_TL", "Control_TR", "Control_BL", "Control_BR")
CONTROL_FOOD_NAME: str = "control_food"
CONTROL_FOOD_COLOR: Tuple[int, int, int] = (120, 120, 120)   # neutral grey: carries no biome meaning
CONTROL_TINT: Tuple[int, int, int] = (226, 226, 226)         # neutral light grey background


def _validated_biomes(base: WorldConfig) -> Tuple[BiomeConfig, ...]:
    """Check that ``base`` can be averaged; raise ValueError with a clear message otherwise."""
    if not base.biomes:
        raise ValueError("control_world: the base world has no biomes to average")
    if len(base.biomes) != 4:
        raise ValueError(f"control_world: expected 4 biomes (2x2 grid), got {len(base.biomes)}")
    for b in base.biomes:
        checks = {
            "food_per_megapixel": b.food_per_megapixel,
            "food.regrow_time": b.food.regrow_time,
            "food.energy": b.food.energy,
            "food.radius": b.food.radius,
            "drag_tangent": b.drag_tangent,
            "drag_ratio": b.drag_ratio,
        }
        for key, value in checks.items():
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"control_world: biome {b.name!r} has non-positive or non-finite {key}={value!r}")
        if not math.isfinite(b.drag_quadratic) or b.drag_quadratic < 0.0:
            raise ValueError(f"control_world: biome {b.name!r} has invalid drag_quadratic={b.drag_quadratic!r}")
    return base.biomes


def control_world_derivation(base: Optional[WorldConfig] = None) -> dict:
    """How every parameter of the control world is derived from ``base`` (for run metadata).

    Weights are the biome AREAS (computed from the 2x2 geometry, so unequal quadrants would also
    be handled). Rules:

      * food_per_megapixel = area-weighted mean density
      * regrow_time        = area-weighted mean regrow time
      * energy per item    = chosen so the ENERGY SUPPLY RATE matches the base world:
            R_b = density_b * energy_b / regrow_b  (energy per Mpx per second when all is eaten)
            R   = area-weighted mean of R_b
            energy = R * regrow_time / food_per_megapixel
        (arithmetic means of each parameter separately would make the control ~9% poorer)
      * radius             = area-weighted mean
      * drag_tangent c_t   = area-weighted mean of drag_tangent
      * normal drag  c_n   = area-weighted mean of (drag_tangent * drag_ratio); drag_ratio = c_n / c_t
      * drag_quadratic     = area-weighted mean

    Returns a JSON-serialisable dict: {"weights", "parameters": {name: {method, inputs, result}},
    "supply_rate_check", "food_item_counts"}.
    """
    base = base or default_world()
    biomes = _validated_biomes(base)
    areas = []
    for index in range(len(biomes)):
        x0, y0, x1, y1 = biome_rect_for(base.width, base.height, index)
        areas.append((x1 - x0) * (y1 - y0))
    total_area = sum(areas)
    if total_area <= 0.0:
        raise ValueError("control_world: total biome area must be positive")
    weights = [a / total_area for a in areas]
    names = [b.name for b in biomes]

    def wmean(values: List[float]) -> float:
        return float(sum(w * v for w, v in zip(weights, values)))

    def entry(method: str, values: List[float], result: float) -> dict:
        return {"method": method, "inputs": dict(zip(names, values)), "result": result}

    density_in = [b.food_per_megapixel for b in biomes]
    regrow_in = [b.food.regrow_time for b in biomes]
    energy_in = [b.food.energy for b in biomes]
    radius_in = [b.food.radius for b in biomes]
    supply_in = [d * e / r for d, e, r in zip(density_in, energy_in, regrow_in)]
    ct_in = [b.drag_tangent for b in biomes]
    cn_in = [b.drag_tangent * b.drag_ratio for b in biomes]
    cq_in = [b.drag_quadratic for b in biomes]

    density = wmean(density_in)
    regrow = wmean(regrow_in)
    supply = wmean(supply_in)
    energy = supply * regrow / density
    radius = wmean(radius_in)
    c_t = wmean(ct_in)
    c_n = wmean(cn_in)
    ratio = c_n / c_t
    c_q = wmean(cq_in)

    parameters = {
        "food_per_megapixel": entry("area-weighted mean", density_in, density),
        "regrow_time": entry("area-weighted mean", regrow_in, regrow),
        "supply_rate": entry("area-weighted mean of density*energy/regrow (energy per Mpx per s)",
                             supply_in, supply),
        "food_energy": entry("supply_rate * regrow_time / food_per_megapixel (matches energy supply rate); "
                             "inputs shown are the base energies for reference", energy_in, energy),
        "food_radius": entry("area-weighted mean", radius_in, radius),
        "drag_tangent": entry("area-weighted mean of drag_tangent", ct_in, c_t),
        "drag_normal": entry("area-weighted mean of drag_tangent*drag_ratio", cn_in, c_n),
        "drag_ratio": {"method": "drag_normal / drag_tangent", "inputs": {"drag_normal": c_n, "drag_tangent": c_t},
                       "result": ratio},
        "drag_quadratic": entry("area-weighted mean", cq_in, c_q),
    }

    control = _build_control(base, density, regrow, energy, radius, c_t, ratio, c_q)
    base_counts = food_item_counts(base)
    ctrl_counts = food_item_counts(control)

    def realised_rate(world: WorldConfig, counts: Dict[str, int]) -> float:
        """Supply rate using the ROUNDED item counts (energy per Mpx per s, whole arena)."""
        area_mpx = world.width * world.height / 1.0e6
        return sum(counts[b.name] * b.food.energy / b.food.regrow_time for b in world.biomes) / area_mpx

    return {
        "base_biomes": names,
        "control_biomes": list(CONTROL_BIOME_NAMES),
        "weights": dict(zip(names, weights)),
        "weight_method": "biome area / total area (from biome_rect geometry)",
        "parameters": parameters,
        "supply_rate_check": {
            "nominal_base": supply,
            "nominal_control": density * energy / regrow,
            "realised_base_rounded_counts": realised_rate(base, base_counts),
            "realised_control_rounded_counts": realised_rate(control, ctrl_counts),
        },
        "food_item_counts": {
            "base": base_counts, "base_total": sum(base_counts.values()),
            "control": ctrl_counts, "control_total": sum(ctrl_counts.values()),
        },
    }


def _build_control(base: WorldConfig, density: float, regrow: float, energy: float, radius: float,
                   c_t: float, ratio: float, c_q: float) -> WorldConfig:
    """Assemble the control WorldConfig from already-derived numbers."""
    food = FoodType(CONTROL_FOOD_NAME, energy, regrow, radius, CONTROL_FOOD_COLOR)
    biomes = tuple(BiomeConfig(name, c_t, ratio, food, density, CONTROL_TINT, c_q) for name in CONTROL_BIOME_NAMES)
    return WorldConfig(width=base.width, height=base.height, biomes=biomes, energy=base.energy)


def control_world(base: Optional[WorldConfig] = None) -> WorldConfig:
    """A HOMOGENEOUS world with the same overall resources and mean medium as ``base`` (BRIEF-001 CTRL).

    ``base`` defaults to ``default_world()`` and is never modified. The four quadrants are identical
    copies that differ ONLY in their names (``CONTROL_BIOME_NAMES``), share one FoodType
    ("control_food") and a neutral grey tint. Width, height and energy config are copied from ``base``.
    See ``control_world_derivation`` for how each parameter is averaged (area-weighted; food energy is
    chosen so the energy SUPPLY RATE matches).

    Note: food item counts are rounded PER QUADRANT, so totals can differ slightly from the base
    (for default_world: control 4 x 92 = 368 items vs heterogeneous 108+90+99+72 = 369).
    Use ``food_item_counts`` to report the actual counts.
    """
    base = base or default_world()
    p = control_world_derivation(base)["parameters"]
    return _build_control(base, p["food_per_megapixel"]["result"], p["regrow_time"]["result"],
                          p["food_energy"]["result"], p["food_radius"]["result"], p["drag_tangent"]["result"],
                          p["drag_ratio"]["result"], p["drag_quadratic"]["result"])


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
        self.patches: PatchConfig = self.config.patches
        validate_patches(self.config, self.patches)
        if self.patches.enabled:
            self._build_patches(seed)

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
        return biome_rect_for(self.width, self.height, index)

    def medium(self, x: float, y: float) -> Tuple[float, float, float]:
        """Drag coefficients (along, across, quadratic-across) at a position; used by every segment."""
        b = self.config.biomes[self.biome_index(x, y)]
        return b.drag_tangent, b.drag_tangent * b.drag_ratio, b.drag_quadratic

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

    # -- drifting fertile patches (BRIEF-002) -------------------------------------- #

    def _build_patches(self, seed: int) -> None:
        """Place the patches and prepare the per-item regrowth bookkeeping.

        With patches ON, an eaten item no longer has a fixed "ready at" time. Instead it carries the
        regrowth time it still needs (``_remaining``, in seconds at normal speed). Every update the
        remaining time shrinks by dt x speed, where speed depends on whether the item lies inside a
        patch right now. ``food_ready_at`` is +inf while an item is regrowing, and is set to the exact
        moment it finished, so the rest of the engine (eating, viewer) works unchanged.
        """
        p = self.patches
        child = np.random.SeedSequence(seed).spawn(PATCH_STREAM_KEY + 1)[PATCH_STREAM_KEY]
        self.patch_rng = np.random.default_rng(child)
        n_b, n_p = len(self.config.biomes), int(p.n_patches)
        self.patch_x = np.zeros((n_b, n_p))
        self.patch_y = np.zeros((n_b, n_p))
        self._patch_bounds = np.zeros((n_b, 4))   # x_lo, y_lo, x_hi, y_hi allowed for patch centres
        for b in range(n_b):
            x0, y0, x1, y1 = self.biome_rect(b)
            lo_x, lo_y, hi_x, hi_y = x0 + p.radius, y0 + p.radius, x1 - p.radius, y1 - p.radius
            self._patch_bounds[b] = (lo_x, lo_y, hi_x, hi_y)
            self.patch_x[b] = self.patch_rng.uniform(lo_x, hi_x, n_p)
            self.patch_y[b] = self.patch_rng.uniform(lo_y, hi_y, n_p)
        self.patch_heading = self.patch_rng.uniform(0.0, 2 * math.pi, (n_b, n_p))

        self._fx = np.asarray(self.food_x, dtype=float)
        self._fy = np.asarray(self.food_y, dtype=float)
        self._fb = np.asarray(self.food_biome, dtype=int)
        self._f_regrow = np.array([self.config.biomes[b].food.regrow_time for b in self.food_biome], dtype=float)
        self._remaining = np.zeros(len(self.food_x))
        self._waiting = np.zeros(len(self.food_x), dtype=bool)
        self._biome_items = [np.flatnonzero(self._fb == b) for b in range(n_b)]
        self._patch_last_update = self.time
        self.food_regrow_speed = np.ones(len(self.food_x))   # current speed multiplier of each item
        self._update_regrow_speed()

    def _update_regrow_speed(self) -> None:
        """Speed multiplier of every item: ``contrast`` x faster inside a patch, re-normalised per biome.

        For a biome with n items of which n_in are inside a patch: m_out = n / (contrast*n_in + n - n_in)
        and m_in = contrast * m_out, so that the SUM of multipliers is exactly n. The biome's supply rate
        (sum of energy x multiplier / regrow time over its items) is then exactly the no-patch value.
        """
        p = self.patches
        r2 = p.radius * p.radius
        for b, items in enumerate(self._biome_items):
            if items.size == 0:
                continue
            dx = self._fx[items, None] - self.patch_x[b][None, :]
            dy = self._fy[items, None] - self.patch_y[b][None, :]
            inside = np.any(dx * dx + dy * dy <= r2, axis=1)
            n, n_in = items.size, int(inside.sum())
            m_out = n / (p.contrast * n_in + (n - n_in))
            self.food_regrow_speed[items] = np.where(inside, p.contrast * m_out, m_out)

    def _move_patches(self, dt: float) -> None:
        """Smooth random drift: the heading wanders, the patch moves at constant speed, and it
        bounces off the edges of its own biome (so it never leaves the biome)."""
        p = self.patches
        self.patch_heading += p.turn_sigma * math.sqrt(dt) * self.patch_rng.standard_normal(self.patch_heading.shape)
        self.patch_x += p.speed * dt * np.cos(self.patch_heading)
        self.patch_y += p.speed * dt * np.sin(self.patch_heading)
        lo_x, lo_y = self._patch_bounds[:, 0:1], self._patch_bounds[:, 1:2]
        hi_x, hi_y = self._patch_bounds[:, 2:3], self._patch_bounds[:, 3:4]
        for coord, lo, hi, axis in ((self.patch_x, lo_x, hi_x, "x"), (self.patch_y, lo_y, hi_y, "y")):
            below, above = coord < lo, coord > hi
            coord[:] = np.where(below, 2 * lo - coord, np.where(above, 2 * hi - coord, coord))
            hit = below | above
            if np.any(hit):
                # reflect the heading: x-wall flips the x component, y-wall flips the y component
                self.patch_heading[:] = np.where(hit, (math.pi - self.patch_heading) if axis == "x"
                                                 else -self.patch_heading, self.patch_heading)
        np.clip(self.patch_x, lo_x, hi_x, out=self.patch_x)   # safety for very large steps
        np.clip(self.patch_y, lo_y, hi_y, out=self.patch_y)

    def _update_patches(self) -> None:
        """Move patches, refresh regrowth speeds, and advance the regrowth of every eaten item."""
        dt = self.time - self._patch_last_update
        if dt <= 0.0:
            return
        self._patch_last_update = self.time
        # Regrowth during the elapsed interval uses the speeds that were valid during it.
        waiting = self._waiting
        if np.any(waiting):
            speed = self.food_regrow_speed[waiting]
            self._remaining[waiting] -= speed * dt
            done_local = self._remaining[waiting] <= 0.0
            if np.any(done_local):
                idx = np.flatnonzero(waiting)[done_local]
                # the exact moment the item finished (overshoot / speed seconds ago): no supply is lost
                ready = self.time + self._remaining[idx] / self.food_regrow_speed[idx]
                for i, t in zip(idx.tolist(), ready.tolist()):
                    self.food_ready_at[i] = t
                self._waiting[idx] = False
                self._remaining[idx] = 0.0
        self._move_patches(dt)
        self._update_regrow_speed()

    def supply_rate_now(self) -> Dict[str, float]:
        """Current energy supply rate of each biome (energy per s if every item were eaten at once).

        Equals ``supply_rates(config)`` at every moment; with patches it is computed from the live
        multipliers, so it doubles as a runtime check of the re-normalisation.
        """
        rates: Dict[str, float] = {}
        for b, biome in enumerate(self.config.biomes):
            if self.patches.enabled:
                items = self._biome_items[b]
                rates[biome.name] = float(np.sum(self.food_regrow_speed[items]) * biome.food.energy
                                          / biome.food.regrow_time)
            else:
                n = sum(1 for k in self.food_biome if k == b)
                rates[biome.name] = n * biome.food.energy / biome.food.regrow_time
        return rates

    def consume_food(self, i: int) -> FoodType:
        """Mark item ``i`` as eaten now and start its regrowth. Returns its food type."""
        food = self.food_type(i)
        if self.patches.enabled:
            self.food_ready_at[i] = math.inf
            self._remaining[i] = food.regrow_time
            self._waiting[i] = True
        else:
            self.food_ready_at[i] = self.time + food.regrow_time
        self.food_eaten_by_type[food.name] += 1
        return food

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
            if self.patches.enabled:
                self._update_patches()
            for creature in self.creatures:
                if creature.alive:
                    self._collect_food(creature)

    def _collect_food(self, creature: Creature) -> None:
        if creature.energy_fraction >= HUNGER_LIMIT:
            return
        x, y = creature.position
        if not (math.isfinite(x) and math.isfinite(y)):
            return  # broken physics state (NaN/inf): the ecosystem removes this creature right after the step
        reach = self._reach[creature.id]
        # Bounding boxes of the creature's segments (left, bottom, right, top). A food item farther than
        # its radius outside EVERY box cannot touch any segment, so the exact (slow) point query is only
        # run on shapes whose box is close enough. This is an exact pre-filter: results are unchanged.
        boxes = []
        for shape in creature.shapes:
            bb = shape.cache_bb()
            boxes.append((shape, bb.left, bb.bottom, bb.right, bb.top))
        for cx in range(int((x - reach) // GRID_CELL), int((x + reach) // GRID_CELL) + 1):
            for cy in range(int((y - reach) // GRID_CELL), int((y + reach) // GRID_CELL) + 1):
                for i in self._grid.get((cx, cy), ()):
                    if self.food_ready_at[i] > self.time:
                        continue
                    fx, fy = self.food_x[i], self.food_y[i]
                    if (fx - x) ** 2 + (fy - y) ** 2 > reach * reach:
                        continue  # clearly too far: skip the exact test
                    food = self.food_type(i)
                    r = food.radius
                    if any(left - r <= fx <= right + r and bottom - r <= fy <= top + r
                           and s.point_query((fx, fy)).distance <= r
                           for s, left, bottom, right, top in boxes):
                        creature.add_energy(food.energy, food.name)
                        self.consume_food(i)
                        if creature.energy_fraction >= HUNGER_LIMIT:
                            return