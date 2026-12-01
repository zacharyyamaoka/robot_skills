"""Store clearance evidence for the exact scene presented to the deployment verifier."""

ID = "VerifyCollisionScene"
KIND = "action"
PORTS = {
    "scene_id": {"type": "std::string", "description": "Current scene identity including its revision"},
}
MOCK_DURATION_S = 3.0


def tick(blackboard, params):
    blackboard.pop("verified_collision_scene", None)
    scene_id = params["scene_id"]
    if not isinstance(scene_id, str) or not scene_id.strip():
        return "FAILURE"
    if blackboard.get("homed") is not True or blackboard.get("power_cycle_flag"):
        return "FAILURE"
    robot = params.get("robot")
    if robot is not None and robot.verify_collision_scene(scene_id) is not True:
        return "FAILURE"
    detect_power_cycle = getattr(robot, "detect_power_cycle", None)
    if callable(detect_power_cycle) and detect_power_cycle():
        blackboard["power_cycle_flag"] = True
        blackboard["homed"] = False
        return "FAILURE"
    blackboard["verified_collision_scene"] = scene_id
    return "SUCCESS"
