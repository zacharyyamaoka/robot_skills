"""The grasp policy now lives in its own package, robot_grasp_selector (/home/bam/robot_grasp_selector): this module re-exports it.

    verdicts = select_grasps(proposals, robot_state, kinematics, scene, params)   # unchanged for callers
    best = next(v for v in verdicts if v.chosen)

WHY a shim (2026-12-06, robot_grasp_selector docs/MIGRATION.md): selection moved out of robot_skills so both arms, the viewer and any
future grasp network share ONE selector (``robot_grasp_selector.select`` -> one pick + every row's gates and scores). The old
``select_grasps -> list[GraspVerdict]`` is ``robot_grasp_selector.compat``, which runs the ``legacy`` policy and is held bit for bit
to this module's pre-move output by tests/test_grasp_select.py's golden case (unchanged). New callers use
``robot_grasp_selector.select`` directly. The dataclasses ARE robot_grasp_selector's, so a GraspCandidate built here is the
selector's own type; the new ones only add defaulted fields (GraspCandidate.detector, RobotState.start_joints / start_tcp_xyz,
GraspScene.success_rate_by_class / points, IkResult.colliding_links), so every old constructor call still works.
"""

from __future__ import annotations

from robot_grasp_selector.compat import (
    CROWDING_FULL_COUNT,
    IK_FAILURE_LABELS,
    STALENESS_FLOOR_SPEED_M_S,
    STALENESS_FULL_DRIFT_M,
    TERMS,
    FailedAttempt,
    GraspCandidate,
    GraspScene,
    GraspVerdict,
    IkFailure,
    IkResult,
    Kinematics,
    RankWeights,
    RefusedPlan,
    RobotState,
    SelectParams,
    flipped_pose,
    grasp_yaw,
    legacy_policy,
    select_grasps,
)
from robot_grasp_selector.inputs import Vector

__all__ = [
    "CROWDING_FULL_COUNT", "IK_FAILURE_LABELS", "STALENESS_FLOOR_SPEED_M_S", "STALENESS_FULL_DRIFT_M", "TERMS", "FailedAttempt",
    "GraspCandidate", "GraspScene", "GraspVerdict", "IkFailure", "IkResult", "Kinematics", "RankWeights", "RefusedPlan", "RobotState",
    "SelectParams", "Vector", "flipped_pose", "grasp_yaw", "legacy_policy", "select_grasps",
]
