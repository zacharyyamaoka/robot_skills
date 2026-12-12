"""Run stock recovery and homing from a script, with optional collision scene verification.

A task (moved from robot_bt.bringup on 2026-12-01, with its trees BringupForTesting and BringupAndVerifyScene, now in
tasks/trees/); `robot_bt.bringup` re-exports it for old scripts. `repo` defaults to this package's tree folder.
"""

from __future__ import annotations

from pathlib import Path

from robot_msgs.behavior import BTState
from robot_msgs.robot import RobotState

from robot_behaviour_tree.repo import Repo
from robot_behaviour_tree.run import BT_COMPONENT, BehaviorTree, bt_state_of, power_cycled

TREES = Path(__file__).resolve().parents[1]  # skills/ tasks/ missions/: BringupForTesting is in tasks/trees/


def run_bringup(
    repo: str | Path | Repo | None,
    state: BTState | RobotState,
    *,
    robot,
    scene_id: str | None = None,
    cold_start: bool = False,
    trace: str | Path | None = None,
) -> BehaviorTree:
    """Run Home after a power cycle, or Recover to Ready then Home on a warm start.

    A known power cycle can be supplied with `cold_start=True`; a driver may also detect it.
    The warm branch needs the deployment’s `recover_to_ready() -> bool` method.
    A nonempty `scene_id` additionally calls the driver's `verify_collision_scene(scene_id) -> bool`.
    The identity must include the deployment's reference or session epoch when available.
    The driver must validate the live scene against that identity and return True only on success.
    """
    if robot is None:
        raise TypeError("bring-up needs a deployment driver")
    if cold_start:
        state = power_cycled(state)
    tree_id = "BringupForTesting"
    if scene_id is not None:
        if not isinstance(scene_id, str) or not scene_id.strip():
            raise ValueError("scene_id must identify the current collision scene revision")
        if not callable(getattr(robot, "verify_collision_scene", None)):
            raise TypeError("scene verification needs verify_collision_scene(scene_id)")
        tree_id = "BringupAndVerifyScene"
        bt_state = bt_state_of(state, tree_id)
        blackboard = {**bt_state.blackboard, "collision_scene_id": scene_id}
        bt_state = bt_state.replace(blackboard=blackboard)
        state = bt_state if isinstance(state, BTState) else state.with_components({BT_COMPONENT: bt_state})

    tree = BehaviorTree(TREES if repo is None else repo, tree_id, robot=robot, trace=trace)
    tree.set_state(state)
    tree.run_until_done()
    return tree


def collision_scene_is_verified(state: BTState | RobotState, scene_id: str) -> bool:
    """Check clearance against the live scene revision and reference or session epoch."""
    blackboard = bt_state_of(state).blackboard
    return (
        isinstance(scene_id, str)
        and bool(scene_id.strip())
        and scene_id == blackboard.get("verified_collision_scene")
        and blackboard.get("homed") is True
        and not blackboard.get("power_cycle_flag")
    )


__all__ = ["TREES", "collision_scene_is_verified", "run_bringup"]
