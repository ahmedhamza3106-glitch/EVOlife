"""creature.py - the physical body of a creature, seen from ABOVE.

genome.py decides WHAT the body is (numbers). This file BUILDS it inside the physics world:

  * every segment    -> a rigid box          (pymunk Body + Poly shape)
  * every connection -> a joint made of three constraints:
        PivotJoint        the hinge that holds two segments together
        RotaryLimitJoint  the range of motion: the joint cannot bend past its limit
        SimpleMotor       the muscle that pushes the joint
  * the controller   -> one oscillator per muscle that says where to swing, and when.
                        (In real animals a network of neurons in the spinal cord does this
                        job: a "central pattern generator".)
  * the medium       -> a sticky fluid with DIRECTIONAL drag (see ``_make_drag``):
                        a linear (viscous, honey-like) part along and across each segment,
                        plus an OPTIONAL quadratic (inertial, water-like) part across it that
                        is evaluated at several points along the segment, so a fast-moving
                        limb tip pushes harder than its base (the paddle effect).
  * the metabolism   -> an energy store that is drained by living and by using muscles.

Viewed from above there is no gravity and no floor. So how can a body move at all?
A wiggling body can only travel if sliding ALONG itself is much easier than sliding SIDEWAYS
(like a snake's scales or a skate's blade). With equal drag in every direction, wiggling
only makes you jiggle in place: we tested this, the creatures moved about 0.6 px in 20 s.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import pymunk

from genome import Genome, SegmentSpec

CAT_WALL: int = 0b01       # collision category of the arena walls
CAT_CREATURE: int = 0b10   # creatures hit walls but not each other

SEGMENT_DENSITY: float = 1.0e-3  # mass per unit of area
MOTOR_GAIN: float = 8.0          # how hard a muscle reacts to "I'm not where I should be"
MOTOR_RATE_LIMIT: float = 10.0   # fastest allowed joint speed (radians per second)
MOVEMENT_THRESHOLD: float = 1.0  # px/s below this is treated as effectively stationary

# Number of points along a segment where the quadratic drag is evaluated (dimensionless).
# Reason: when a limb rotates, its tip moves faster than its base, and quadratic drag grows with
# the square of the local speed, so the drag must be sampled along the length, not only at the centre.
QUAD_DRAG_SAMPLES: int = 5

# A "medium" answers: at world position (x, y), how strong is the drag?
# It returns (c_tangent, c_normal, c_quadratic): linear drag along the body, linear drag sideways,
# and quadratic sideways drag (0 = purely viscous medium, the quadratic term is then skipped).
Medium = Callable[[float, float], Tuple[float, float, float]]


# --------------------------------------------------------------------------- #
# Metabolism settings
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class EnergyConfig:
    """Energy economy shared by all creatures of an experiment (abstract energy units)."""

    capacity_per_mass: float = 20.0   # how much energy a body can store, per unit of mass
    initial_fraction: float = 1.0     # founders start with this fraction of their capacity
    basal_per_mass: float = 0.3       # energy burnt per second just by being alive, per unit of mass
    actuation_coeff: float = 3.0e-6   # energy burnt per unit of mechanical work done by muscles


# --------------------------------------------------------------------------- #
# Small geometry helpers
# --------------------------------------------------------------------------- #


def _perimeter_point(half_w: float, half_h: float, angle: float) -> Tuple[float, float]:
    """Where a ray leaving a box's centre at ``angle`` exits the box (box frame)."""
    dx, dy = math.cos(angle), math.sin(angle)
    tx = half_w / abs(dx) if abs(dx) > 1e-9 else math.inf  # distance to a vertical side
    ty = half_h / abs(dy) if abs(dy) > 1e-9 else math.inf  # distance to a horizontal side
    t = min(tx, ty)                                        # the nearer side is where it exits
    return dx * t, dy * t


def _rotate(v: Tuple[float, float], angle: float) -> Tuple[float, float]:
    c, s = math.cos(angle), math.sin(angle)
    return v[0] * c - v[1] * s, v[0] * s + v[1] * c


def estimate_mass(genome: Genome) -> float:
    """The body mass a genome will have once built (area times density)."""
    return sum(s.length * s.width for s in genome.decode()) * SEGMENT_DENSITY


def quadratic_sample_points(length: float, samples: int = QUAD_DRAG_SAMPLES) -> Tuple[float, ...]:
    """Positions (body frame, along the segment's length axis) where quadratic drag is evaluated.

    The segment is cut into ``samples`` equal pieces and each piece is represented by its midpoint:
    x_i = ((i + 0.5) / N - 0.5) * L, which runs symmetrically from near -L/2 to near +L/2.
    """
    if samples < 1:
        raise ValueError(f"samples must be >= 1, got {samples}")
    return tuple(((i + 0.5) / samples - 0.5) * length for i in range(samples))


def quadratic_normal_drag(v_n: float, omega: float, c_q: float, points: Tuple[float, ...], ds: float,
                          mass: float, moment: float, dt: float) -> Tuple[float, float]:
    """Apply quadratic (inertial) sideways drag to one segment for one step; return (v_n, omega).

    The point of the segment at distance x along its axis moves sideways with speed
    u = v_n + omega * x (v_n = sideways speed of the centre, omega = spin; in pymunk a positive
    omega moves the +x end towards the segment's left normal, the same direction as v_n).
    Each sample piece feels a force -c_q * |u| * u * ds. Using the lagged factor
    k_i = c_q * |u_i| * ds (>= 0) the force is linear in q = (v_n, omega):

        F = -D q,   D = sum_i k_i * [[1, x_i], [x_i, x_i^2]]

    and the step is taken IMPLICITLY: (M + dt*D) q_new = M q with M = diag(mass, moment).
    D is positive semi-definite, so this can only remove kinetic energy, for any dt (stable).
    The 2x2 system is solved by hand (no numpy) because this runs for every segment, every step.
    """
    s0 = s1 = s2 = 0.0
    for x in points:
        k = c_q * abs(v_n + omega * x) * ds
        s0 += k
        s1 += k * x
        s2 += k * x * x
    a11 = mass + dt * s0
    a12 = dt * s1
    a22 = moment + dt * s2
    b1 = mass * v_n
    b2 = moment * omega
    det = a11 * a22 - a12 * a12   # > 0: mass*moment > 0 and D is a sum of PSD matrices
    return (b1 * a22 - a12 * b2) / det, (a11 * b2 - a12 * b1) / det


def _make_drag(length: float, mass: float, moment: float, medium: Medium):
    """Build the function pymunk calls every step to update one segment's velocity.

    Resistive force theory (how slender swimmers like worms and eels are modelled):
    the drag force on a segment is proportional to its length and to its speed, with a
    DIFFERENT coefficient for motion along the segment (c_t) and across it (c_n).
    Dividing by the mass gives a rate at which each velocity component fades; an
    exponential fade is stable for any time step.

    If the medium also has quadratic drag (c_q > 0), it is applied afterwards (operator
    splitting) by ``quadratic_normal_drag``, only to the sideways motion and the spin.
    Sliding along the segment (skin friction) stays purely linear. With c_q == 0 that
    branch is skipped entirely, so results are bit-for-bit the same as before.
    """
    k_lin = length / mass                    # drag per unit mass for a segment of this length
    k_rot = (length ** 3 / 12.0) / moment    # same idea for spinning
    points = quadratic_sample_points(length) # sample positions along the length axis (body x-axis)
    ds = length / QUAD_DRAG_SAMPLES          # length represented by each sample point

    def velocity_func(body: pymunk.Body, gravity, damping, dt):
        pymunk.Body.update_velocity(body, gravity, damping, dt)  # pymunk's normal update (no gravity here)
        c_t, c_n, c_q = medium(body.position.x, body.position.y) # the local fluid
        ux, uy = body.rotation_vector                            # unit vector along the segment
        vx, vy = body.velocity
        v_along = vx * ux + vy * uy                              # speed along the segment
        v_across = -vx * uy + vy * ux                            # speed across the segment
        v_along *= math.exp(-c_t * k_lin * dt)
        v_across *= math.exp(-c_n * k_lin * dt)
        body.velocity = (v_along * ux - v_across * uy, v_along * uy + v_across * ux)
        body.angular_velocity *= math.exp(-c_n * k_rot * dt)
        if c_q > 0.0:                                            # water-like inertial drag (optional)
            v_across, omega = quadratic_normal_drag(v_across, body.angular_velocity, c_q, points, ds,
                                                    mass, moment, dt)
            body.velocity = (v_along * ux - v_across * uy, v_along * uy + v_across * ux)
            body.angular_velocity = omega

    return velocity_func


@dataclass
class _Joint:
    """Bookkeeping for one actuated joint (one muscle)."""

    spec: SegmentSpec
    parent_body: pymunk.Body
    child_body: pymunk.Body
    rest_angle: float          # the joint angle at birth, used as the zero point
    motor: pymunk.SimpleMotor


# --------------------------------------------------------------------------- #
# The creature
# --------------------------------------------------------------------------- #


class Creature:
    """A genome expressed as a physical, living body."""

    def __init__(self, genome: Genome, creature_id: int, energy_config: Optional[EnergyConfig] = None) -> None:
        if creature_id <= 0:
            raise ValueError("creature_id must be a positive integer")
        self.genome = genome
        self.id = creature_id
        self.specs: List[SegmentSpec] = genome.decode()  # the body plan (from genome.py)
        self._energy_cfg = energy_config

        self.bodies: List[pymunk.Body] = []
        self.shapes: List[pymunk.Poly] = []
        self._joints: List[_Joint] = []
        self._constraints: List[pymunk.Constraint] = []
        self._space: Optional[pymunk.Space] = None

        self.age: float = 0.0
        # How hard each segment's muscle is working right now, 0..1 (torso = 0): used to light up muscles.
        self.activity: List[float] = [0.0] * len(self.specs)

        # Life statistics
        self.path_length: float = 0.0
        self._last_position: Optional[Tuple[float, float]] = None
        self.initial_position: Optional[Tuple[float, float]] = None
        self.net_displacement: float = 0.0
        self.moving_time: float = 0.0
        self.stationary_time: float = 0.0
        self.movement_activity: float = 0.0
        self.alive: bool = True
        self.death_time: Optional[float] = None
        self.energy_capacity: float = math.inf
        self.energy: float = math.inf
        self.energy_spent: float = 0.0
        self.energy_gained: float = 0.0
        self.diet: Dict[str, float] = {}   # energy eaten, by food type
        self.offspring: int = 0

    # -- building the body --------------------------------------------------- #

    def build(self, space: pymunk.Space, position: Tuple[float, float], angle: float = 0.0,
              medium: Optional[Medium] = None) -> None:
        """Create all bodies, shapes and joints in ``space``; the torso starts at ``position``."""
        if self._space is not None:
            raise RuntimeError("This creature has already been built")
        self._space = space
        # Same group number for all parts of one creature: its parts never collide with each other.
        group_filter = pymunk.ShapeFilter(group=self.id, categories=CAT_CREATURE, mask=CAT_WALL)

        self._make_segment(self.specs[0], position, angle, group_filter, medium)  # the torso
        placements = [(position, angle)]  # world position and angle of each segment built so far

        for spec in self.specs[1:]:
            parent_spec = self.specs[spec.parent]
            parent_pos, parent_angle = placements[spec.parent]
            parent_body = self.bodies[spec.parent]

            # 1) Where on the parent's edge does the limb attach? (in the parent's own frame)
            anchor = _perimeter_point(parent_spec.length / 2, parent_spec.width / 2, spec.attach_angle)
            offset = _rotate(anchor, parent_angle)                  # same point, in the world frame
            pivot_world = (parent_pos[0] + offset[0], parent_pos[1] + offset[1])

            # 2) The limb grows outward from that point, pointing along the attach direction.
            child_angle = parent_angle + spec.attach_angle
            half = _rotate((spec.length / 2, 0.0), child_angle)
            child_pos = (pivot_world[0] + half[0], pivot_world[1] + half[1])
            child_body = self._make_segment(spec, child_pos, child_angle, group_filter, medium)
            placements.append((child_pos, child_angle))

            # 3) Connect them with a hinge, a range-of-motion limit and a muscle.
            hinge = pymunk.PivotJoint(parent_body, child_body, anchor, (-spec.length / 2, 0.0))
            rest = child_angle - parent_angle
            limit = pymunk.RotaryLimitJoint(parent_body, child_body, rest - spec.limit, rest + spec.limit)
            motor = pymunk.SimpleMotor(parent_body, child_body, 0.0)
            motor.max_force = spec.strength

            space.add(hinge, limit, motor)
            self._constraints.extend((hinge, limit, motor))
            self._joints.append(_Joint(spec, parent_body, child_body, rest, motor))

        if self._energy_cfg is not None:
            cfg = self._energy_cfg
            self.energy_capacity = cfg.capacity_per_mass * self.total_mass
            self.energy = cfg.initial_fraction * self.energy_capacity
        self.initial_position = (self.bodies[0].position.x, self.bodies[0].position.y)
        self._last_position = self.initial_position

    def _make_segment(self, spec: SegmentSpec, position, angle, group_filter, medium) -> pymunk.Body:
        """One rigid box. Its mass and moment of inertia come from its size and density."""
        body = pymunk.Body()
        body.position = position
        body.angle = angle
        shape = pymunk.Poly.create_box(body, (spec.length, spec.width))
        shape.density = SEGMENT_DENSITY
        shape.friction = 0.4
        shape.elasticity = 0.0
        shape.filter = group_filter
        self._space.add(body, shape)
        if medium is not None:
            body.velocity_func = _make_drag(spec.length, body.mass, body.moment, medium)
        self.bodies.append(body)
        self.shapes.append(shape)
        return body

    def remove(self) -> None:
        """Take the whole creature out of the physics world."""
        if self._space is None:
            return
        self._space.remove(*self._constraints, *self.shapes, *self.bodies)
        self._constraints.clear(); self.shapes.clear(); self.bodies.clear(); self._joints.clear()
        self._space = None

    # -- the controller and the metabolism ------------------------------------ #

    def joint_angle(self, joint: _Joint) -> float:
        """How far a joint is bent right now, relative to how it was born."""
        return joint.child_body.angle - joint.parent_body.angle - joint.rest_angle

    def step(self, dt: float) -> None:
        """Update every muscle and the energy store. Call once per step, BEFORE ``space.step``.

        For each joint:
          1. target = amplitude * sin(2*pi*frequency*time + phase)   <- the oscillator
          2. error  = target - current joint angle                    <- "how far off am I?"
          3. the motor speed is proportional to that error            <- the muscle reacts
        This is a feedback loop, like a stretch reflex.
        """
        if not self.alive:
            self.age += dt
            return

        power = 0.0  # mechanical power the muscles delivered during the previous step
        for j in self._joints:
            s = j.spec
            target = s.amplitude * math.sin(2.0 * math.pi * s.frequency * self.age + s.phase)
            error = target - self.joint_angle(j)
            rate = max(-MOTOR_RATE_LIMIT, min(MOTOR_RATE_LIMIT, MOTOR_GAIN * error))
            j.motor.rate = -rate  # (pymunk measures the motor speed with the opposite sign)
            self.activity[s.index] = abs(rate) / MOTOR_RATE_LIMIT
            if self._energy_cfg is not None:
                relative_speed = j.child_body.angular_velocity - j.parent_body.angular_velocity
                power += abs(j.motor.impulse / dt * relative_speed)  # torque x angular speed
        self.age += dt

        pos = self.bodies[0].position
        if self._last_position is not None:
            self.path_length += math.hypot(pos.x - self._last_position[0], pos.y - self._last_position[1])
        self._last_position = (pos.x, pos.y)

        if self.initial_position is not None:
            self.net_displacement = math.hypot(pos.x - self.initial_position[0], pos.y - self.initial_position[1])

        current_speed = self.speed
        if current_speed >= MOVEMENT_THRESHOLD:
            self.moving_time += dt
            self.movement_activity += current_speed * dt
        else:
            self.stationary_time += dt

        if self._energy_cfg is not None:
            cfg = self._energy_cfg
            cost = (cfg.basal_per_mass * self.total_mass + cfg.actuation_coeff * power) * dt
            self.energy -= cost
            self.energy_spent += cost
            if self.energy <= 0.0:
                self._die()

    def _die(self) -> None:
        """Starvation: the muscles go limp."""
        self.energy = 0.0
        self.alive = False
        self.death_time = self.age
        for j in self._joints:
            j.motor.rate = 0.0
            j.motor.max_force = 0.0
        self.activity = [0.0] * len(self.specs)

    def add_energy(self, amount: float, kind: str = "food") -> float:
        """Eat: add energy (up to capacity). Returns the amount actually absorbed."""
        if not self.alive or self._energy_cfg is None:
            return 0.0
        absorbed = min(amount, self.energy_capacity - self.energy)
        self.energy += absorbed
        self.energy_gained += absorbed
        self.diet[kind] = self.diet.get(kind, 0.0) + absorbed
        return absorbed

    def pay_energy(self, amount: float) -> None:
        """Spend energy on something other than metabolism (reproduction)."""
        self.energy = max(0.0, self.energy - amount)

    def set_energy(self, amount: float) -> None:
        self.energy = min(amount, self.energy_capacity)

    # -- observation --------------------------------------------------------- #

    def is_numerically_valid(self) -> bool:
        """True if every body's position, velocity, angle and spin are finite numbers.

        Physics can occasionally blow up (NaN / inf). Such a creature must be removed before it
        poisons the rest of the simulation. This is only a check: it changes nothing and uses no RNG.
        """
        # Speed trick: NaN and inf survive addition (inf + -inf = NaN), so ONE isfinite() on the sum
        # of the six numbers detects any bad value. (A false alarm would need finite values near
        # 1e308, far beyond anything physical here.)
        total = 0.0
        for b in self.bodies:
            px, py = b.position
            vx, vy = b.velocity
            total += px + py + vx + vy + b.angle + b.angular_velocity
        return math.isfinite(total)

    @property
    def position(self) -> Tuple[float, float]:
        p = self.bodies[0].position
        return p.x, p.y

    @property
    def speed(self) -> float:
        """Current speed of the torso, in px per second."""
        v = self.bodies[0].velocity
        return math.hypot(v.x, v.y)

    @property
    def average_speed(self) -> float:
        """Average speed over lifetime using cumulative path length divided by elapsed time."""
        return self.path_length / max(self.age, 1.0e-9)

    @property
    def moving_fraction(self) -> float:
        total = self.moving_time + self.stationary_time
        if total <= 0.0:
            return 0.0
        return self.moving_time / total

    @property
    def stationary_fraction(self) -> float:
        total = self.moving_time + self.stationary_time
        if total <= 0.0:
            return 0.0
        return self.stationary_time / total

    @property
    def energy_fraction(self) -> float:
        return 1.0 if self._energy_cfg is None else self.energy / self.energy_capacity

    @property
    def total_mass(self) -> float:
        return sum(b.mass for b in self.bodies)

    @property
    def segment_count(self) -> int:
        return len(self.specs)