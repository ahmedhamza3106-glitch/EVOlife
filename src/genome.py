"""genome.py - the genetic code of an EvoLife creature.

Biology analogy
---------------
* GENOTYPE  - the inherited information. Here it is a table of numbers (our "DNA").
* PHENOTYPE - the body that results from reading that information.
* ``Genome.decode()`` plays the role of gene expression: it reads the numbers and
  produces a description of the body (how many segments, how long, how strong...).

This file contains NO physics. It only turns numbers into a description of a body.
The physical body itself is built later, in creature.py.

How the genome is organised
---------------------------
The genome is a table (a NumPy array) with one ROW per body segment and one
COLUMN per gene:

              active  parent  attach_angle  length  width  ...  strength
    segment 0   .      .          .          0.41    0.77   ...     .        <- root (torso)
    segment 1  0.83   0.10       0.62        0.55    0.20   ...    0.71      <- a limb
    segment 2  0.12    ...                                                   <- not active

Every gene is a number between 0 and 1. Keeping all genes in the same range makes
mutation and crossover (evolution.py) simple: they never need to know what a gene means.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

# --------------------------------------------------------------------------- #
# 1. The structure of the genetic code
# --------------------------------------------------------------------------- #

MAX_SEGMENTS: int = 8  # the largest body a genome can describe (rows of the table)
MAX_CLUTCH: int = 5    # the most offspring one reproduction event can produce

# One name per column. The ORDER matters: it defines which column holds which gene.
GENE_NAMES: Tuple[str, ...] = (
    "active",        # is this segment present at all? (present if the value > 0.5)
    "parent",        # which earlier segment does it attach to?
    "attach_angle",  # on which side of the parent does the limb grow?
    "length",        # length of the segment
    "width",         # thickness of the segment
    "limit",         # how far the joint may bend, either way
    "amplitude",     # how strongly the muscle swings (fraction of the limit)
    "frequency",     # how fast the muscle swings
    "phase",         # timing offset, so different limbs can move out of step
    "strength",      # maximum muscle force
    "clutch",        # ORGANISM-level gene, read from the torso row only: litter size (1 to 5)
)
N_GENES: int = len(GENE_NAMES)

# A dictionary that answers "which column is the gene called X?"  ->  GENE_INDEX["length"] == 3
GENE_INDEX: Dict[str, int] = {name: i for i, name in enumerate(GENE_NAMES)}

ACTIVE_THRESHOLD: float = 0.5  # a segment exists only if its "active" gene is above this

# --------------------------------------------------------------------------- #
# 2. From a number in [0, 1] to a real-world value
# --------------------------------------------------------------------------- #

# (minimum, maximum) of each gene in real units: pixels, radians, hertz, force.
GENE_RANGES: Dict[str, Tuple[float, float]] = {
    "attach_angle": (-math.pi, math.pi),
    "length": (20.0, 70.0),
    "width": (6.0, 18.0),
    "limit": (0.3, 1.4),
    "amplitude": (0.2, 1.0),
    "frequency": (0.5, 3.0),
    "phase": (0.0, 2.0 * math.pi),
    "strength": (5.0e3, 1.0e5),
}
# The torso (root segment) is bigger than a limb, so it has its own ranges.
ROOT_LENGTH_RANGE: Tuple[float, float] = (30.0, 60.0)
ROOT_WIDTH_RANGE: Tuple[float, float] = (20.0, 36.0)


# Default mutation settings: deliberately NOT small (as requested), so that offspring differ
# visibly from their parent. About 8 of the ~88 genes get a nudge and, in roughly two out of
# three offspring, one gene is completely re-drawn. These are STARTING values; the viewer lets
# you scale them up and down live (keys M / N).
DEFAULT_MUTATION_RATE: float = 0.09   # chance that any single gene is nudged
DEFAULT_MUTATION_SIGMA: float = 0.15  # typical size of a nudge (15% of a gene's range)
DEFAULT_RESET_RATE: float = 0.013     # chance that a gene is replaced by a brand-new random value


def lerp(unit: float, bounds: Tuple[float, float]) -> float:
    """Map ``unit`` (0..1) linearly onto ``bounds``.

    Example: lerp(0.5, (20, 70)) -> 45.0   (halfway between 20 and 70)
    """
    low, high = bounds
    return low + float(unit) * (high - low)


# --------------------------------------------------------------------------- #
# 3. The decoded description of one body segment
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)  # frozen = read-only: a description should never change by accident
class SegmentSpec:
    """Everything creature.py needs to know in order to build ONE segment."""

    index: int            # position in the decoded body (0 = torso)
    parent: Optional[int]  # index of the segment it is attached to (None for the torso)
    attach_angle: float   # radians, measured in the parent's own frame
    length: float
    width: float
    limit: float          # joint limit, radians
    amplitude: float      # swing size of the muscle, radians
    frequency: float      # hertz
    phase: float          # radians
    strength: float       # maximum muscle force


# --------------------------------------------------------------------------- #
# 4. The genome itself
# --------------------------------------------------------------------------- #


class Genome:
    """The genetic code of one creature: a (MAX_SEGMENTS x N_GENES) table in [0, 1]."""

    __slots__ = ("genes",)

    def __init__(self, genes: np.ndarray) -> None:
        genes = np.asarray(genes, dtype=np.float64)
        if genes.shape != (MAX_SEGMENTS, N_GENES):
            raise ValueError(f"Genome must have shape {(MAX_SEGMENTS, N_GENES)}, got {genes.shape}")
        # np.clip forces every value into [0, 1], so a genome can never be invalid.
        self.genes = np.clip(genes, 0.0, 1.0)

    # -- creating genomes --------------------------------------------------- #

    @classmethod
    def random(cls, rng: np.random.Generator) -> "Genome":
        """A genome with random genes (used for the first creatures)."""
        return cls(rng.random((MAX_SEGMENTS, N_GENES)))

    @classmethod
    def default(cls) -> "Genome":
        """A hand-designed ancestor: a torso with two legs that swing in opposite phase.

        It stands stably but is NOT an efficient walker (in a quick physics test it
        shuffled about 55 px and stopped). That is intentional: it is a known, simple
        starting point for tests and demos, and a "wild type" to compare evolved
        creatures against.
        """
        genes = np.zeros((MAX_SEGMENTS, N_GENES))

        def set_row(row: int, **values: float) -> None:
            for name, value in values.items():
                genes[row, GENE_INDEX[name]] = value

        set_row(0, length=0.5, width=0.5, clutch=0.3)  # the torso: medium size, litter of 2
        # Two legs. attach_angle 0.70 and 0.80 both point downwards; the phases
        # 0.0 and 0.5 are half a cycle apart, so the legs alternate.
        for row, angle, phase in ((1, 0.70, 0.0), (2, 0.80, 0.5)):
            set_row(row, active=1.0, parent=0.0, attach_angle=angle, length=0.6, width=0.3,
                    limit=0.5, amplitude=0.8, frequency=0.4, phase=phase, strength=0.5)
        return cls(genes)

    # -- inheritance: cloning and mutation ------------------------------------ #

    @property
    def clutch_size(self) -> int:
        """How many offspring this creature tries to produce at once (1 to MAX_CLUTCH).

        The "clutch" gene of the torso row (0..1) is split into MAX_CLUTCH equal bands.
        """
        return 1 + min(MAX_CLUTCH - 1, int(self.genes[0, GENE_INDEX["clutch"]] * MAX_CLUTCH))

    def copy(self) -> "Genome":
        """An exact clone: the same genes in a new, independent object."""
        return Genome(self.genes.copy())

    def mutate(
        self,
        rng: np.random.Generator,
        rate: float = DEFAULT_MUTATION_RATE,
        sigma: float = DEFAULT_MUTATION_SIGMA,
        reset_rate: float = DEFAULT_RESET_RATE,
    ) -> "Genome":
        """Return a MUTATED COPY. The original genome is never changed.

        Two kinds of mutation, like in real DNA:
          * small nudge  - each gene has a chance ``rate`` of being shifted a little
                           (a random amount, typically +/- ``sigma``). Most mutations are like this.
          * big reset    - each gene has a tiny chance ``reset_rate`` of being replaced by a
                           completely random value. Rare, but it can open up new body plans.
        """
        genes = self.genes.copy()
        nudged = rng.random(genes.shape) < rate          # True where a gene gets a small change
        genes[nudged] += rng.normal(0.0, sigma, size=int(nudged.sum()))
        redrawn = rng.random(genes.shape) < reset_rate   # True where a gene is re-drawn entirely
        genes[redrawn] = rng.random(int(redrawn.sum()))
        return Genome(genes)  # the constructor clips everything back into [0, 1]

    def distance_to(self, other: "Genome") -> float:
        """How different two genomes are: 0 = identical, larger = more different."""
        return float(np.mean(np.abs(self.genes - other.genes)))

    # -- saving and loading (so experiments can be stored on disk) ----------- #

    def to_list(self) -> List[List[float]]:
        return self.genes.tolist()

    @classmethod
    def from_list(cls, data: List[List[float]]) -> "Genome":
        return cls(np.array(data, dtype=np.float64))

    def describe(self) -> str:
        """A readable text report: the gene table, then the body it produces."""
        lines = ["            " + " ".join(f"{n[:6]:>6}" for n in GENE_NAMES)]
        for r in range(MAX_SEGMENTS):
            lines.append(f"segment {r}   " + " ".join(f"{v:6.2f}" for v in self.genes[r]))
        lines.append("")
        for seg in self.decode():
            who = "torso" if seg.parent is None else f"child of segment {seg.parent}"
            lines.append(f"  segment {seg.index} ({who}): length={seg.length:5.1f}px "
                         f"width={seg.width:4.1f}px freq={seg.frequency:.2f}Hz")
        return "\n".join(lines)

    # -- gene expression: genotype -> phenotype ------------------------------ #

    def decode(self) -> List[SegmentSpec]:
        """Read the genes and return the body plan as a list of segment descriptions.

        Two steps:
          1. Decide WHICH segments exist and how they are connected.
          2. Convert each existing segment's genes into real physical values.
        """
        structure = self._build_structure()
        return [
            self._express(original, new_index, parent)
            for new_index, (original, parent) in enumerate(structure)
        ]

    def _build_structure(self) -> List[Tuple[int, Optional[int]]]:
        """Step 1: which segments exist, and who is whose parent?

        Returns a list of ``(row_in_table, parent_position_in_this_list)``.

        Rules that guarantee a valid body for ANY genome:
          * The torso (row 0) always exists.
          * A segment may only attach to a row ABOVE it. So a parent always comes
            before its child, and the body is a tree: no loops, no orphans.
          * If a segment is inactive, or its parent was removed, it is removed too.
            (Like losing a limb together with everything that grows out of it.)
        """
        g = self.genes
        structure: List[Tuple[int, Optional[int]]] = [(0, None)]
        position_of: Dict[int, int] = {0: 0}  # table row -> position in `structure`

        for row in range(1, MAX_SEGMENTS):
            if g[row, GENE_INDEX["active"]] <= ACTIVE_THRESHOLD:
                continue  # gene says "not present"
            # Turn the 0..1 gene into a row number in [0, row-1].
            parent_row = min(int(g[row, GENE_INDEX["parent"]] * row), row - 1)
            if parent_row not in position_of:
                continue  # the parent itself was removed, so this limb goes too
            position_of[row] = len(structure)
            structure.append((row, position_of[parent_row]))
        return structure

    def _express(self, row: int, index: int, parent: Optional[int]) -> SegmentSpec:
        """Step 2: convert one row of genes into physical values."""
        values = self.genes[row]

        def gene(name: str, bounds: Tuple[float, float]) -> float:
            return lerp(values[GENE_INDEX[name]], bounds)

        if parent is None:  # the torso: it has size but no joint and no muscle
            return SegmentSpec(
                index=index, parent=None, attach_angle=0.0,
                length=gene("length", ROOT_LENGTH_RANGE),
                width=gene("width", ROOT_WIDTH_RANGE),
                limit=0.0, amplitude=0.0, frequency=0.0, phase=0.0, strength=0.0,
            )

        limit = gene("limit", GENE_RANGES["limit"])
        return SegmentSpec(
            index=index, parent=parent,
            attach_angle=gene("attach_angle", GENE_RANGES["attach_angle"]),
            length=gene("length", GENE_RANGES["length"]),
            width=gene("width", GENE_RANGES["width"]),
            limit=limit,
            # amplitude is stored as a FRACTION of the limit, so a muscle can never
            # be asked to swing further than its joint is allowed to bend.
            amplitude=limit * gene("amplitude", GENE_RANGES["amplitude"]),
            frequency=gene("frequency", GENE_RANGES["frequency"]),
            phase=gene("phase", GENE_RANGES["phase"]),
            strength=gene("strength", GENE_RANGES["strength"]),
        )


# --------------------------------------------------------------------------- #
# 5. Self-test and demonstration:  python src/genome.py
# --------------------------------------------------------------------------- #


def _self_test() -> None:
    rng = np.random.default_rng(0)

    # Every random genome must decode into a valid body.
    for _ in range(2000):
        body = Genome.random(rng).decode()
        assert body[0].parent is None, "the torso must always exist"
        assert 1 <= len(body) <= MAX_SEGMENTS
        for seg in body[1:]:
            assert seg.parent is not None and seg.parent < seg.index, "a parent must come first"

    # Saving, loading and cloning must not change anything.
    g = Genome.random(np.random.default_rng(1))
    assert np.array_equal(g.genes, Genome.from_list(g.to_list()).genes), "save/load must not change genes"
    clone = g.copy()
    assert clone is not g and g.decode() == clone.decode() and g.distance_to(clone) == 0.0

    # The default ancestor: a torso and two legs, litter size 2.
    assert len(Genome.default().decode()) == 3 and Genome.default().clutch_size == 2

    # Litter size is always between 1 and MAX_CLUTCH, and every size occurs.
    sizes = {Genome.random(rng).clutch_size for _ in range(500)}
    assert sizes == set(range(1, MAX_CLUTCH + 1)), sizes

    # Mutation: never edits the parent, stays in [0, 1], and respects its rate.
    before = g.genes.copy()
    child = g.mutate(rng, rate=0.5, sigma=0.1, reset_rate=0.0)
    assert np.array_equal(g.genes, before), "mutate() must not change the original"
    assert child.genes.min() >= 0.0 and child.genes.max() <= 1.0
    assert g.mutate(rng, rate=0.0, reset_rate=0.0).distance_to(g) == 0.0, "rate 0 = exact clone"
    changed = np.mean([np.mean(g.mutate(rng, rate=0.2, reset_rate=0.0).genes != g.genes) for _ in range(300)])
    assert abs(changed - 0.2) < 0.03, f"about 20% of genes should change, got {changed:.3f}"

    print("self-test passed: valid bodies, cloning, saving, default ancestor, mutation")


if __name__ == "__main__":
    _self_test()
    print("\n=== The default ancestor ===\n")
    print(Genome.default().describe())
    print("\n=== A random genome ===\n")
    print(Genome.random(np.random.default_rng(42)).describe())
    print("\n=== The ancestor after 5 successive mutations (rate 0.2, to make changes visible) ===\n")
    mutant = Genome.default()
    rng = np.random.default_rng(7)
    for _ in range(5):
        mutant = mutant.mutate(rng, rate=0.2)
    print(f"distance from the ancestor: {mutant.distance_to(Genome.default()):.3f}")
    print(mutant.describe())