"""Store clearance evidence for the exact scene presented to the deployment verifier."""

ID = "VerifyCollisionScene"
KIND = "action"
PORTS = {
    "scene_id": {"type": "std::string", "description": "Current scene identity including its revision"},
}
MOCK_DURATION_S = 3.0


def scene_reference_current(blackboard, robot):
    """A fresh reboot or a missing required observation invalidates the referenced geometry."""
    if robot is None:
        return True
    detect = getattr(robot, "detect_power_cycle", None)
    if callable(detect):
        verdict = detect()
    elif blackboard.get("scene_requires_boot_observation"):
        boot = getattr(robot, "board_boot_verdict", None)
        verdict = False if callable(boot) and boot() == "SAME_BOOT" else None
    else:
        return True
    if verdict is False:
        return True
    blackboard.update(power_cycle_flag=True, homed=False, electrical_checked=False)
    blackboard.pop("verified_collision_scene", None)
    return False


def tick(blackboard, params):
    blackboard.pop("verified_collision_scene", None)
    scene_id = params["scene_id"]
    if not isinstance(scene_id, str) or not scene_id.strip():
        return "FAILURE"
    if blackboard.get("homed") is not True or blackboard.get("power_cycle_flag"):
        return "FAILURE"
    robot = params.get("robot")
    if not scene_reference_current(blackboard, robot):
        return "FAILURE"
    if robot is not None and robot.verify_collision_scene(scene_id) is not True:
        return "FAILURE"
    if not scene_reference_current(blackboard, robot):
        return "FAILURE"
    blackboard["verified_collision_scene"] = scene_id
    return "SUCCESS"
