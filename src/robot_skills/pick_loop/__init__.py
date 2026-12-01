"""Pick and place loop v1: a three-resource pipeline (arm, camera view, perception) with pre-armed regrasps.

`grasp_rank` reranks a grasp list; `loop.PickLoop` orchestrates an injected branching controller,
planner, detector and camera; `skill.PickLoopSkill` runs it as one stateful behaviour-tree action.
Imports robot_msgs only. Contract: pick_loop_agent specs/contract.md §C3.
"""

from .grasp_rank import FailedAttempt, GraspCandidate, RankContext, RankedGrasp, RankWeights, rank
from .loop import (
    DROP_AT_LIFT,
    PLACE_MODES,
    BranchingController,
    Detector,
    LoopEvent,
    PickLoop,
    PickLoopConfig,
    PickPlan,
    PickPlanner,
    ReadyPlan,
    SnapshotCamera,
)
from .skill import ControlLoop, PickLoopSkill

__all__ = [
    "DROP_AT_LIFT",
    "PLACE_MODES",
    "BranchingController",
    "ControlLoop",
    "Detector",
    "FailedAttempt",
    "GraspCandidate",
    "LoopEvent",
    "PickLoop",
    "PickLoopConfig",
    "PickLoopSkill",
    "PickPlan",
    "PickPlanner",
    "RankContext",
    "RankWeights",
    "RankedGrasp",
    "ReadyPlan",
    "SnapshotCamera",
    "rank",
]
