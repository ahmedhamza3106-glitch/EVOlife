"""analytics.py - measuring what evolution is doing.

Three tools, none of which influences who survives (selection comes from the environment):

1. TRAITS   - a few measurable features of a body (limbs, size, reach, agility, power).
2. COLOURS  - each creature is coloured by the trait it emphasises most, so evolutionary
              trends are visible at a glance (for example, a purple lineage = more limbs).
3. SCORECARD- several different measures of "success" shown side by side. They are for
              WATCHING only: if one measure were used to pick parents, evolution would
              run in a single direction.

All traits are PER-LIMB averages (except limb count and torso size), so they are independent
of each other: a creature with many limbs is not automatically "powerful" just because it has
more muscles.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Sequence, Tuple

import colorsys
import numpy as np

from genome import Genome, SegmentSpec

# --------------------------------------------------------------------------- #
# 1. Traits
# --------------------------------------------------------------------------- #

TRAIT_NAMES: Tuple[str, ...] = ("limbs", "size", "reach", "agility", "power")

TRAIT_DESCRIPTIONS: Dict[str, str] = {
    "limbs": "number of limbs",
    "size": "torso area",
    "reach": "average limb length",
    "agility": "average swing speed of limbs",
    "power": "average muscle strength",
}

# Colour of each class. Chosen once, in advance, so that colours never get re-interpreted
# after looking at the results.
CLASSES: Dict[str, Tuple[str, Tuple[int, int, int]]] = {
    "limbs": ("Many limbs", (150, 80, 200)),     # purple
    "size": ("Big body", (215, 70, 60)),         # red
    "reach": ("Long limbs", (60, 120, 215)),     # blue
    "agility": ("Fast swing", (70, 175, 90)),    # green
    "power": ("Strong muscles", (225, 190, 40)),  # yellow
    "generalist": ("Generalist", (150, 150, 156)),  # grey: nothing stands out
}
GENERALIST_THRESHOLD: float = 0.6  # a trait must be this many standard deviations above average


def trait_vector(specs: Sequence[SegmentSpec]) -> np.ndarray:
    """Measure the five traits of a body plan."""
    torso, limbs = specs[0], specs[1:]
    n = len(limbs)
    return np.array([
        float(n),
        torso.length * torso.width,
        float(np.mean([s.length for s in limbs])) if n else 0.0,
        float(np.mean([s.frequency for s in limbs])) if n else 0.0,
        float(np.mean([s.strength for s in limbs])) if n else 0.0,
    ])


@lru_cache(maxsize=1)
def baseline() -> Tuple[np.ndarray, np.ndarray]:
    """Mean and spread of each trait among 3000 random genomes: the fixed reference
    "ordinary creature". Traits are judged against this, so a colour keeps its meaning
    through the whole experiment."""
    rng = np.random.default_rng(12345)
    vectors = np.array([trait_vector(Genome.random(rng).decode()) for _ in range(3000)])
    return vectors.mean(axis=0), vectors.std(axis=0) + 1e-9


def trait_z(vector: np.ndarray) -> np.ndarray:
    """How many standard deviations each trait is above the reference average."""
    mean, std = baseline()
    return (vector - mean) / std


def classify(vector: np.ndarray) -> Tuple[str, float]:
    """The class of a body (its most emphasised trait) and how strongly it specialises."""
    z = trait_z(vector)
    best = int(np.argmax(z))
    if z[best] < GENERALIST_THRESHOLD:
        return "generalist", float(z[best])
    return TRAIT_NAMES[best], float(z[best])


def class_color(class_key: str, specialization: float, energy_fraction: float = 1.0) -> Tuple[int, int, int]:
    """Colour of a creature: hue = class, saturation = how specialised, brightness = how well fed."""
    brightness = 0.50 + 0.45 * min(max(energy_fraction, 0.0), 1.0)  # hungry creatures look darker
    if class_key == "generalist":   # no hue at all: plain grey, so it can never be confused with a class
        level = int(255 * brightness * 0.78)
        return (level, level, level)
    hue, _sat, _val = colorsys.rgb_to_hsv(*(c / 255 for c in CLASSES[class_key][1]))
    saturation = 0.30 + 0.20 * min(max(specialization, 0.0), 2.5)   # 0.30 .. 0.80
    return tuple(int(255 * c) for c in colorsys.hsv_to_rgb(hue, saturation, brightness))


def trait_levels(vector: np.ndarray) -> List[float]:
    """Each trait as 0..1 for drawing bars (0 = 2 SD below the reference, 1 = 3 SD above)."""
    return [float(min(max((z + 2.0) / 5.0, 0.0), 1.0)) for z in trait_z(vector)]


# --------------------------------------------------------------------------- #
# 2b. Population measurements for experiments (BRIEF-001)
#
# Pure functions on plain data (lists of numbers / strings). They only DESCRIBE a population;
# nothing here is ever read by the simulation, so they cannot act as a fitness function.
# Every function returns NaN values for an empty population (nothing to measure).
# --------------------------------------------------------------------------- #


def trait_z_means(trait_vectors: Sequence[np.ndarray]) -> Dict[str, float]:
    """Mean z-score of each trait over a population.

    ``trait_vectors`` are RAW trait vectors from ``trait_vector`` (as stored in LifeRecord.traits);
    each is converted with ``trait_z`` (fixed random-genome baseline) and then averaged.
    Returns {"z_limbs": ..., "z_size": ..., ...}.
    """
    if len(trait_vectors) == 0:
        return {f"z_{name}": float("nan") for name in TRAIT_NAMES}
    z = np.array([trait_z(np.asarray(v, dtype=float)) for v in trait_vectors])
    if z.ndim != 2 or z.shape[1] != len(TRAIT_NAMES):
        raise ValueError(f"trait vectors must have {len(TRAIT_NAMES)} entries each, got shape {z.shape}")
    means = z.mean(axis=0)
    return {f"z_{name}": float(m) for name, m in zip(TRAIT_NAMES, means)}


def class_shares(trait_classes: Sequence[str]) -> Dict[str, float]:
    """Fraction (0..1) of the population in each of the six classes of ``CLASSES``.

    Returns {"share_limbs": ..., ..., "share_generalist": ...}; the shares sum to 1.
    Unknown class names raise ValueError (they would silently break the sum).
    """
    n = len(trait_classes)
    if n == 0:
        return {f"share_{key}": float("nan") for key in CLASSES}
    counts = {key: 0 for key in CLASSES}
    for key in trait_classes:
        if key not in counts:
            raise ValueError(f"unknown trait class {key!r}; expected one of {list(CLASSES)}")
        counts[key] += 1
    return {f"share_{key}": counts[key] / n for key in CLASSES}


def single_segment_share(segment_counts: Sequence[int]) -> float:
    """Fraction (0..1) of bodies made of the torso only (segment count 1 = no limbs)."""
    if len(segment_counts) == 0:
        return float("nan")
    return float(sum(1 for n in segment_counts if n == 1) / len(segment_counts))


def mean_limb_count(segment_counts: Sequence[int]) -> float:
    """Mean number of limbs (segments minus the torso) over a population."""
    if len(segment_counts) == 0:
        return float("nan")
    return float(np.mean([n - 1 for n in segment_counts]))


def population_measures(trait_vectors: Sequence[np.ndarray], trait_classes: Sequence[str],
                        segment_counts: Sequence[int]) -> Dict[str, float]:
    """All BRIEF-001 population measures in one flat dict (column name -> value).

    The three sequences must describe the same creatures in the same order.
    """
    if not (len(trait_vectors) == len(trait_classes) == len(segment_counts)):
        raise ValueError("trait_vectors, trait_classes and segment_counts must have the same length")
    return {
        **trait_z_means(trait_vectors),
        **class_shares(trait_classes),
        "single_segment_share": single_segment_share(segment_counts),
        "mean_limb_count": mean_limb_count(segment_counts),
    }


# --------------------------------------------------------------------------- #
# 3. Scorecard: several kinds of success, side by side
# --------------------------------------------------------------------------- #


def scorecard(records: dict, creatures: dict, now: float, top: int = 3) -> Dict[str, List[Tuple[str, str]]]:
    """Top creatures and lineages under several different criteria.

    ``records``   maps creature id -> life record (all creatures that ever lived)
    ``creatures`` maps creature id -> live Creature object (for up-to-date numbers)
    Returns {criterion: [(who, value), ...]}.
    """
    rows = []
    for cid, rec in records.items():
        live = creatures.get(cid)
        if live is not None:
            gained, spent, path, offspring = live.energy_gained, live.energy_spent, live.path_length, live.offspring
        else:
            gained, spent, path, offspring = rec.energy_gained, rec.energy_spent, rec.path_length, rec.offspring
        end = rec.death_time if rec.death_time is not None else now
        rows.append((cid, end - rec.birth_time, offspring, gained, spent, path))

    def best(key, fmt, minimum_life=0.0):
        pool = [r for r in rows if r[1] >= minimum_life]
        pool.sort(key=key, reverse=True)
        return [(f"#{r[0]}", fmt(r)) for r in pool[:top]]

    # The unit is in the title so that each entry stays short enough for the panel.
    card = {
        "Longest lived (s)": best(lambda r: r[1], lambda r: f"{r[1]:.0f}"),
        "Most offspring (kids)": best(lambda r: r[2], lambda r: f"{r[2]}"),
        "Best forager (energy in / out)": best(lambda r: r[3] / max(r[4], 1e-9),
                                              lambda r: f"{r[3] / max(r[4], 1e-9):.1f}", 30.0),
        "Explorer (px travelled)": best(lambda r: r[5], lambda r: f"{r[5]:.0f}"),
    }

    # Lineage persistence: how many descendants of each founder are alive right now?
    alive_by_lineage: Dict[int, int] = {}
    for cid, creature in creatures.items():
        if creature.alive:
            founder = records[cid].founder_id
            alive_by_lineage[founder] = alive_by_lineage.get(founder, 0) + 1
    ranked = sorted(alive_by_lineage.items(), key=lambda kv: kv[1], reverse=True)[:top]
    card["Biggest lineage (alive now)"] = [(f"L{f}", str(n)) for f, n in ranked]
    return card


def movement_summary(records: dict, creatures: dict, now: float) -> Dict[str, float]:
    """Aggregate movement summaries for the current living population.

    This is intentionally lightweight and designed to be compatible with the
    existing history/record flow rather than creating a separate metrics system.
    """
    living = [c for c in creatures.values() if c.alive]
    if not living:
        return {
            "mean_speed": 0.0,
            "mean_path_length": 0.0,
            "mean_net_displacement": 0.0,
            "mean_average_speed": 0.0,
            "moving_fraction": 0.0,
            "stationary_fraction": 0.0,
            "stationary_count": 0,
        }

    return {
        "mean_speed": float(np.mean([c.speed for c in living])),
        "mean_path_length": float(np.mean([c.path_length for c in living])),
        "mean_net_displacement": float(np.mean([c.net_displacement for c in living])),
        "mean_average_speed": float(np.mean([c.average_speed for c in living])),
        "moving_fraction": float(np.mean([c.moving_fraction for c in living])),
        "stationary_fraction": float(np.mean([c.stationary_fraction for c in living])),
        "stationary_count": sum(1 for c in living if c.speed < 1.0),
    }


def movement_by_class(records: dict, creatures: dict, now: float) -> Dict[str, Dict[str, float]]:
    """Movement summaries grouped by existing trait class."""
    groups: Dict[str, List[Creature]] = {key: [] for key in CLASSES}
    for cid, creature in creatures.items():
        if creature.alive:
            groups.get(records[cid].trait_class, []).append(creature)

    summary: Dict[str, Dict[str, float]] = {}
    for key, members in groups.items():
        if not members:
            continue
        summary[key] = {
            "mean_speed": float(np.mean([c.speed for c in members])),
            "mean_path_length": float(np.mean([c.path_length for c in members])),
            "mean_net_displacement": float(np.mean([c.net_displacement for c in members])),
            "mean_average_speed": float(np.mean([c.average_speed for c in members])),
            "moving_fraction": float(np.mean([c.moving_fraction for c in members])),
        }
    return summary