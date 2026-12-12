"""robot_skills' BT leaves again, each as a plain function with `@leaf` (robot_bt.function_leaf): what it reads, what it
writes. Moved from robot_bt's examples/function_leaves.py with the leaves (2026-12-01); robot_bt keeps the twins of its
fixture leaves only.

`register(Repo.load(TREES), *collect(this module), replace=True)` runs the same trees with them, and PreflightCheck's dry
runs match the file leaves' (tests/test_function_leaves.py).

    python3 /home/bam/robot_skills/examples/function_leaves.py        # prints each leaf's ID, kind, inputs and ports
"""

from __future__ import annotations

import sys
from pathlib import Path

TREES = Path(__file__).resolve().parents[1] / "src" / "robot_skills"  # the tree folder: skills/ tasks/ missions/
sys.path[:0] = [str(TREES.parent)]

from robot_behaviour_tree.function_leaf import action, condition  # noqa: E402


def _file_leaf(stem: str):
    """The file leaf `<layer>/**/leaves/<stem>.py`, loaded the way robot_bt loads it (a twin reuses its tick)."""
    import importlib.util

    path = next(TREES.glob(f"**/leaves/{stem}.py"))
    spec = importlib.util.spec_from_file_location(f"robot_skills_twin_{stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@condition
def is_faulted(faulted, robot=None):
    """Is the robot faulted (a controller fault, a stop in a singularity, a crashed script)?"""
    is_faulted = getattr(robot, "is_faulted", None)
    if callable(is_faulted) and is_faulted():
        return True, {"faulted": True}
    return faulted is True



@action(outputs=["camera_pose"])
def refresh_hand_eye_pose(camera, camera_pose, robot=None, now_s=None):
    """Refresh the camera pose when the identified pose passes the freshness and held-out checks."""
    tick = _file_leaf("refresh_hand_eye").tick

    # WHY use the file leaf's promotion policy: the old-pose validity decision must
    # agree for in-process trees and the registered function example.
    board = {"camera": camera, "camera_pose": camera_pose}
    status = tick(board, {"robot": robot, "now_s": now_s})
    updated_pose = board.get("camera_pose")
    return status, {"camera_pose": updated_pose} if updated_pose != camera_pose else {}



@action(outputs=["mass_parameters", "mass_fit_needs_follow_up"])
def identify_masses_round(poses, mass_follow_up_poses, mass_parameters, mass_fit_needs_follow_up,
                          robot=None, follow_up=False):
    """Collect one round of mass evidence and retain unresolved terms for another round."""
    tick = _file_leaf("identify_masses").tick

    board = {key: value for key, value in (
        ("poses", poses), ("mass_follow_up_poses", mass_follow_up_poses),
        ("mass_parameters", mass_parameters), ("mass_fit_needs_follow_up", mass_fit_needs_follow_up),
    ) if value is not None}
    status = tick(board, {"robot": robot, "follow_up": follow_up})
    return status, {key: board.get(key) for key in ("mass_parameters", "mass_fit_needs_follow_up")}



@action(outputs=["joint_limits_report", "joint_limit_rung_report", "joint_limit_last_completed_rung"])
def probe_joint_limits_ladder(joint, rungs, robot=None):
    """Probe a rising schedule and stop after the first tripped rung."""
    leaf = _file_leaf("probe_joint_limits")
    OUTPUTS, tick = leaf.OUTPUTS, leaf.tick

    board = {"joint": joint, "rungs": rungs}
    status = tick(board, {"robot": robot})
    return status, {key: board.get(key) for key in OUTPUTS}



@action(outputs=["last_good_speed", "speed_ladder_report"])
def speed_ladder_rung(tape, speeds, robot=None):
    """Run the guarded speed ladder and retain the last clear speed."""
    leaf = _file_leaf("speed_ladder_rung")
    OUTPUTS, tick = leaf.OUTPUTS, leaf.tick

    board = {"tape": tape, "speeds": speeds}
    status = tick(board, {"robot": robot})
    return status, {key: board.get(key) for key in OUTPUTS}



@action
def clear_faulted():
    """Mark the robot no longer faulted."""
    return {"faulted": False, "last_error": None}



@action(mock_duration_s=20.0)
def recover_to_ready(robot=None):
    """Recover the robot to its measured Ready pose."""
    return robot is None or robot.recover_to_ready() is True



@action(outputs=["verified_collision_scene", "power_cycle_flag", "homed"], mock_duration_s=3.0)
def verify_collision_scene(homed, power_cycle_flag, scene_id="", robot=None):
    """Store clearance evidence for the exact scene presented to the deployment verifier."""
    cleared = {"verified_collision_scene": None}
    if not isinstance(scene_id, str) or not scene_id.strip() or homed is not True or power_cycle_flag:
        return False, cleared
    if robot is not None and robot.verify_collision_scene(scene_id) is not True:
        return False, cleared
    detect_power_cycle = getattr(robot, "detect_power_cycle", None)
    if callable(detect_power_cycle) and detect_power_cycle():
        return False, {**cleared, "power_cycle_flag": True, "homed": False}
    return {"verified_collision_scene": scene_id}



@condition
def is_electrical_checked(electrical_checked):
    """Has the electrical speed ramp passed since the last power cycle or reassembly?"""
    return electrical_checked is True



@action(outputs=["electrical_checked"])
def set_electrical_checked():
    """Mark the electrical ramp passed."""
    return {"electrical_checked": True}



@action(outputs=["electrical_checked"])
def clear_electrical_checked():
    """Forget that the electrical ramp passed."""
    return {"electrical_checked": False}



@condition
def has_collision_scene(collision_scene_id):
    """Is there a collision scene to check against?"""
    return isinstance(collision_scene_id, str) and bool(collision_scene_id.strip())



@condition
def is_collision_scene_verified(collision_scene_id, verified_collision_scene):
    """Was the current collision scene already verified?"""
    return isinstance(collision_scene_id, str) and bool(collision_scene_id.strip()) and verified_collision_scene == collision_scene_id



@condition
def can_scan_scene(robot=None):
    """Can the robot scan its scene with a camera?"""
    return callable(getattr(robot, "scan_scene", None))



@action(outputs=["collision_scene_id", "last_error"])
def scan_scene(robot=None):
    """Scan the scene; its identity becomes the collision scene."""
    if robot is None:
        return True
    scan = getattr(robot, "scan_scene", None)
    scene_id = scan() if callable(scan) else None
    if not isinstance(scene_id, str) or not scene_id.strip():
        return False, {"last_error": "ScanScene: no camera scan, or it returned no scene identity"}
    return {"collision_scene_id": scene_id}



@condition(ports={"capability": {"description": "A capability the script declared, e.g. camera"}})
def uses(uses, capability=""):
    """Does this script use the capability? (`preflight(..., uses=("camera",))`)"""
    return capability in (uses or ())



@condition(outputs=["last_error"])
def has_camera(robot=None):
    """Does the robot have a camera it can calibrate? (a dry run pretends it does)"""
    if robot is None or callable(getattr(robot, "calibrate_camera", None)):
        return True
    return False, {"last_error": "the script uses the camera, but this robot has no camera (no calibrate_camera())"}



# WHY no `=None` defaults on blackboard reads: a parameter with a default is a PORT (read from the XML), not a blackboard
# key, so `camera_calibration=None` always saw None (found 2026-12-01 by tests/test_bt_trees.py's twin check).
@condition
def is_camera_calibrated(camera_calibration):
    """Is the camera calibrated?"""
    return bool(camera_calibration)



@action(outputs=["camera_calibration", "last_error"], mock_duration_s=60.0)
def calibrate_camera(homed, robot=None):
    """Calibrate the camera to the robot; the driver's calibration id is kept."""
    if robot is None:
        return {"camera_calibration": "mock"}
    if homed is not True:
        return False, {"last_error": "CalibrateCamera: the arm is not homed"}
    result = robot.calibrate_camera()
    if not result:
        return False, {"last_error": "CalibrateCamera: the driver's camera calibration failed"}
    return {"camera_calibration": result if isinstance(result, str) else True}



@action(outputs=["gates"], mock_duration_s=lambda budget_s, fail_reason: 0.0 if fail_reason else float(budget_s))
def run_gate(gates, inject_fail, last_error, gate_id="", budget_s=0.0, has_check="true", fail_reason="", robot=None,
             now_s=None):
    """Run one acceptance gate and record its status under `gates`."""
    tick = _file_leaf("run_gate").tick

    board = {"gates": gates, "inject_fail": inject_fail, "last_error": last_error}
    status = tick(board, {"gate_id": gate_id, "budget_s": budget_s, "has_check": has_check,
                          "fail_reason": fail_reason, "robot": robot, "now_s": now_s})
    return status, {"gates": board["gates"]}



@condition
def is_stage_green(gates, stage="", gates_csv=""):
    """Did every gate of this acceptance stage pass?"""
    tick = _file_leaf("is_stage_green").tick

    return tick({"gates": gates}, {"stage": stage, "gates": gates_csv}) == "SUCCESS"


if __name__ == "__main__":
    from robot_behaviour_tree.function_leaf import collect

    for item in collect(sys.modules[__name__]):
        ports = ", ".join(f"{name}={spec['default']}" for name, spec in item.PORTS.items())
        print(f"{item.KIND:<9} {item.ID:<22} reads {list(item.INPUTS)!s:<24} ports {ports}")
