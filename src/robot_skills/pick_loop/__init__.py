"""Pick and place loop v1: a three-resource pipeline (arm, camera view, perception) with pre-armed regrasps.

`grasp_rank` reranks a grasp list; `loop.PickLoop` orchestrates an injected branching controller,
planner, detector and camera. Imports robot_msgs only. Contract: pick_loop_agent specs/contract.md §C3.
"""

from .grasp_rank import FailedAttempt, GraspCandidate, RankContext, RankedGrasp, RankWeights, rank
from .intercept import Intercept, constant_velocity, solve_intercept
from .loop import (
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

__all__ = [
    "BranchingController",
    "Detector",
    "FailedAttempt",
    "GraspCandidate",
    "Intercept",
    "LoopEvent",
    "PickLoop",
    "PickLoopConfig",
    "PickPlan",
    "PickPlanner",
    "RankContext",
    "RankWeights",
    "RankedGrasp",
    "ReadyPlan",
    "SnapshotCamera",
    "constant_velocity",
    "rank",
    "solve_intercept",
]
