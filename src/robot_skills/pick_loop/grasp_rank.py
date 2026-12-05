"""Greedy grasp rerank for the pick loop: hard filters, then a weighted sum of normalised terms.

WHY greedy and hand-weighted (Zach, Dec 1 2026 note): the regrasp choice should be "good enough, not
optimal" with tuned weights. The same rank serves the first choice and the regrasp (where the
near-failure, same-object and staleness terms pay for re-using an old list). Table: docs/DESIGN.md
of pick_loop_agent, §"The rerank objective".

WHY a thin wrapper now (2026-12-05): the policy is ONE pure function, `grasp_select.select_grasps` (every proposal back
with its terms, verdict and IK answer; docs/GRASP_POLICY.md). `rank()` keeps its callers' signature: its two callbacks
(``reachable``, ``arm_eta_s``) are asked exactly as before, and its rows are select_grasps' shared core's, held to the
pre-refactor output bit for bit by tests/test_grasp_select.py.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

from .grasp_select import (
    CROWDING_FULL_COUNT,
    STALENESS_FLOOR_SPEED_M_S,
    STALENESS_FULL_DRIFT_M,
    TERMS,
    FailedAttempt,
    GraspCandidate,
    RankWeights,
    Vector,
    _leaves,
    _margins,
    _position_now,
    _ranked,
)

UNREACHABLE = "unreachable (IK fails)"  # the reason a False from ``reachable`` gives (pick_loop_agent rig_rank reads these words)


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
    eta = context.arm_eta_s
    margins = _margins(candidates, now_xyz, context.downstream_axis, context.exit_coordinate_m,
                       lambda i: eta(candidates[i]) if eta is not None else 0.0)
    reasons = [_rejection(c, margin, context) for c, margin in zip(candidates, margins)]
    rows = _ranked(candidates, now_xyz, margins, reasons, now_s=context.now_s, tcp_xyz=context.tcp_xyz,
                   class_priority=context.class_priority, failed=context.failed, attempts_by_object=context.attempts_by_object,
                   downstream_axis=context.downstream_axis, weights=weights)
    return [RankedGrasp(candidates[index], total, terms, reasons[index]) for index, total, terms, _ in rows]


def _rejection(cand: GraspCandidate, margin_s: float | None, context: RankContext) -> str | None:
    if context.allowed_classes is not None and cand.class_id not in context.allowed_classes:
        return f"class {cand.class_id!r} not allowed"
    if context.reachable is not None and not context.reachable(cand):
        return UNREACHABLE
    if margin_s is not None and margin_s < 0.0:
        return _leaves(margin_s)
    return None


__all__ = [
    "CROWDING_FULL_COUNT", "STALENESS_FLOOR_SPEED_M_S", "STALENESS_FULL_DRIFT_M", "TERMS", "UNREACHABLE", "FailedAttempt",
    "GraspCandidate", "RankContext", "RankWeights", "RankedGrasp", "rank",
]
