"""``rank()`` (the older callback API: ``RankContext.reachable`` / ``arm_eta_s``) now lives in robot_grasp_selector.compat.

WHY a shim (2026-12-06): see grasp_select.py. ``rank`` asks its two callbacks exactly as before and its rows are held to the
pre-refactor output bit for bit by tests/test_grasp_select.py (unchanged).
"""

from __future__ import annotations

from robot_grasp_selector.compat import (
    CROWDING_FULL_COUNT,
    STALENESS_FLOOR_SPEED_M_S,
    STALENESS_FULL_DRIFT_M,
    TERMS,
    UNREACHABLE,
    FailedAttempt,
    GraspCandidate,
    RankContext,
    RankedGrasp,
    RankWeights,
    rank,
)
from robot_grasp_selector.inputs import Vector

__all__ = [
    "CROWDING_FULL_COUNT", "STALENESS_FLOOR_SPEED_M_S", "STALENESS_FULL_DRIFT_M", "TERMS", "UNREACHABLE", "FailedAttempt",
    "GraspCandidate", "RankContext", "RankWeights", "RankedGrasp", "Vector", "rank",
]
