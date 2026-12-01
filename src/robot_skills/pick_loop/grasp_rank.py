"""Greedy grasp rerank for the pick loop: hard filters, then a weighted sum of normalised terms.

WHY greedy and hand-weighted (Zach, Dec 1 2026 note): the regrasp choice should be "good enough, not
optimal" with tuned weights. The same rank serves the first choice and the regrasp (where the
near-failure, same-object and staleness terms pay for re-using an old list). Table: docs/DESIGN.md
of pick_loop_agent, §"The rerank objective".
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from robot_msgs.manipulation import GraspPose

Vector = tuple[float, float, float]

# Staleness: drift = image age x (speed + this), so a static list still ages slowly (m/s).
STALENESS_FLOOR_SPEED_M_S = 0.02
# Drift at which the staleness term saturates at -1: about one jaw opening (m).
STALENESS_FULL_DRIFT_M = 0.05
# Neighbours inside the jaw footprint at which the crowding term saturates at -1.
CROWDING_FULL_COUNT = 3


@dataclass(frozen=True)
class GraspCandidate:
    grasp: GraspPose  # pose in the robot base frame
    object_id: str
    class_id: str
    score: float  # detector quality, ~[0, 1]
    xyz: Vector  # object centre (base frame) at seen_s
    seen_s: float  # stamp of the image it came from
    height_m: float = 0.0  # top height above the support
    velocity_xyz: Vector = (0.0, 0.0, 0.0)
    neighbours_in_jaws: int = 0


@dataclass(frozen=True)
class FailedAttempt:
    xyz: Vector
    object_id: str
    t_s: float


@dataclass(frozen=True)
class RankContext:
    now_s: float
    tcp_xyz: Vector
    allowed_classes: frozenset[str] | None = None  # None = all
    class_priority: Mapping[str, float] = field(default_factory=dict)
    failed: tuple[FailedAttempt, ...] = ()
    attempts_by_object: Mapping[str, int] = field(default_factory=dict)
    reachable: Callable[[GraspCandidate], bool] | None = None
    downstream_axis: Vector = (1.0, 0.0, 0.0)  # belt direction
    exit_coordinate_m: float | None = None  # along downstream_axis; None = static
    arm_eta_s: Callable[[GraspCandidate], float] | None = None  # time for the arm to reach it


@dataclass(frozen=True)
class RankWeights:
    quality: float = 1.0
    class_priority: float = 0.5
    fifo: float = 0.5
    top: float = 0.3
    travel: float = 0.3
    near_failure: float = 1.0
    near_failure_sigma_m: float = 0.05
    same_object: float = 0.7
    staleness: float = 0.2
    crowding: float = 0.3
    time_margin: float = 0.3
    time_margin_cap_s: float = 2.0


TERMS = (
    "quality", "class_priority", "fifo", "top", "travel", "near_failure",
    "same_object", "staleness", "crowding", "time_margin",
)


@dataclass(frozen=True)
class RankedGrasp:
    candidate: GraspCandidate
    total: float
    terms: Mapping[str, float]  # weighted term values, keys as RankWeights fields
    rejected: str | None = None  # hard-filter reason; rejected rows sort last


def rank(
    candidates: Iterable[GraspCandidate],
    context: RankContext,
    weights: RankWeights = RankWeights(),
) -> list[RankedGrasp]:
    """Best first. Ties break by object_id, then by input order, so the result never depends on luck."""
    candidates = list(candidates)
    now_xyz = [_position_now(c, context.now_s) for c in candidates]
    margins = [_time_margin_s(c, xyz, context) for c, xyz in zip(candidates, now_xyz)]
    reasons = [_rejection(c, margin, context) for c, margin in zip(candidates, margins)]

    # Relative terms (fifo, top, travel) normalise over the candidates that survive the filters.
    passing = [i for i, reason in enumerate(reasons) if reason is None] or list(range(len(candidates)))
    axis = _unit(context.downstream_axis)
    downstream = [_dot(xyz, axis) for xyz in now_xyz]
    distances = [_distance(xyz, context.tcp_xyz) for xyz in now_xyz]
    best_priority = max((p for p in context.class_priority.values()), default=0.0)

    rows = []
    for index, cand in enumerate(candidates):
        raw = {
            "quality": min(max(cand.score, 0.0), 1.0),
            "class_priority": (
                context.class_priority.get(cand.class_id, 0.0) / best_priority if best_priority > 0.0 else 0.0
            ),
            "fifo": _min_max(downstream[index], [downstream[i] for i in passing]),
            "top": _min_max(cand.height_m, [candidates[i].height_m for i in passing]),
            "travel": -_over_max(distances[index], [distances[i] for i in passing]),
            "near_failure": -_near_failure(now_xyz[index], context.failed, weights.near_failure_sigma_m),
            "same_object": -(1.0 - 0.5 ** context.attempts_by_object.get(cand.object_id, 0)),
            "staleness": -_staleness(cand, context.now_s),
            "crowding": -min(cand.neighbours_in_jaws, CROWDING_FULL_COUNT) / CROWDING_FULL_COUNT,
            "time_margin": (
                0.0
                if margins[index] is None
                else min(max(margins[index], 0.0), weights.time_margin_cap_s) / weights.time_margin_cap_s
            ),
        }
        terms = {name: getattr(weights, name) * raw[name] for name in TERMS}
        rows.append((index, RankedGrasp(cand, sum(terms.values()), terms, reasons[index])))

    rows.sort(key=lambda item: (item[1].rejected is not None, -item[1].total, item[1].candidate.object_id, item[0]))
    return [row for _, row in rows]


def _rejection(cand: GraspCandidate, margin_s: float | None, context: RankContext) -> str | None:
    if context.allowed_classes is not None and cand.class_id not in context.allowed_classes:
        return f"class {cand.class_id!r} not allowed"
    if context.reachable is not None and not context.reachable(cand):
        return "unreachable (IK fails)"
    if margin_s is not None and margin_s < 0.0:
        return f"will leave the reach {-margin_s:.2f} s before the arm gets there"
    return None


def _time_margin_s(cand: GraspCandidate, xyz_now: Vector, context: RankContext) -> float | None:
    """Seconds between the arm arriving and the item leaving the reach; None off a belt."""
    if context.exit_coordinate_m is None:
        return None
    axis = _unit(context.downstream_axis)
    along = _dot(xyz_now, axis)
    speed = _dot(cand.velocity_xyz, axis)
    if along >= context.exit_coordinate_m:
        to_exit = -math.inf if speed >= 0.0 else math.inf
    elif speed <= 0.0:
        to_exit = math.inf
    else:
        to_exit = (context.exit_coordinate_m - along) / speed
    eta = context.arm_eta_s(cand) if context.arm_eta_s is not None else 0.0
    return to_exit - eta


def _position_now(cand: GraspCandidate, now_s: float) -> Vector:
    age = max(now_s - cand.seen_s, 0.0)
    return tuple(p + v * age for p, v in zip(cand.xyz, cand.velocity_xyz))  # type: ignore[return-value]


def _near_failure(xyz: Vector, failed: Sequence[FailedAttempt], sigma_m: float) -> float:
    if not failed or sigma_m <= 0.0:
        return 0.0
    return max(math.exp(-(_distance(xyz, miss.xyz) ** 2) / (2.0 * sigma_m**2)) for miss in failed)


def _staleness(cand: GraspCandidate, now_s: float) -> float:
    age = max(now_s - cand.seen_s, 0.0)
    drift = age * (_norm(cand.velocity_xyz) + STALENESS_FLOOR_SPEED_M_S)
    return min(drift / STALENESS_FULL_DRIFT_M, 1.0)


def _min_max(value: float, population: Sequence[float]) -> float:
    low, high = min(population), max(population)
    return 0.0 if high - low < 1e-12 else min(max((value - low) / (high - low), 0.0), 1.0)


def _over_max(value: float, population: Sequence[float]) -> float:
    high = max(population)
    return 0.0 if high < 1e-12 else min(value / high, 1.0)


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _norm(a: Sequence[float]) -> float:
    return math.sqrt(_dot(a, a))


def _distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _unit(a: Sequence[float]) -> Vector:
    length = _norm(a)
    if length < 1e-12:
        return (1.0, 0.0, 0.0)
    return tuple(x / length for x in a)  # type: ignore[return-value]


__all__ = ["FailedAttempt", "GraspCandidate", "RankContext", "RankWeights", "RankedGrasp", "rank"]
