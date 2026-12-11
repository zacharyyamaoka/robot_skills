"""Play a named joint trajectory, sped up or slowed down by a time factor.

Sends the trajectory to the robot's joint trajectory controller and waits for it to finish. `time_factor` scales
speed: 0.1 plays it ten times slower than nominal, 1.0 at full speed. The mock takes `nominal_duration_s / time_factor`
and records which trajectory ran last.

With a robot attached (`params["robot"]`), calls `robot.execute_joint_trajectory(trajectory, time_factor)` and waits.
The robot answers a dict: `ok` (False when a guard stopped the motion: the leaf fails) and what it measured, written to
the blackboard for the checks that follow: `peak_tracking_error_deg`, `max_tracking_error_deg`, `peak_bus_voltage_v`,
`max_bus_voltage_v`. A number the robot did not measure is removed, never left over from the motion before.
"""

ID = "ExecuteJointTrajectory"
KIND = "action"
PORTS = {
    "trajectory": {
        "direction": "input",
        "type": "string",
        "default": "",
        "description": "Name of the joint trajectory to play",
    },
    "time_factor": {
        "direction": "input",
        "type": "double",
        "default": "1.0",
        "description": "Speed scale: 0.1 is ten times slower than nominal, 1.0 is full speed",
    },
    "nominal_duration_s": {
        "direction": "input",
        "type": "double",
        "default": "10",
        "description": "How long the trajectory takes at time factor 1.0, seconds",
    },
}
MOCK_DURATION_S = 10.0


def mock_duration_s(params):
    nominal = float(params.get("nominal_duration_s") or PORTS["nominal_duration_s"]["default"])
    factor = float(params.get("time_factor") or PORTS["time_factor"]["default"])
    return nominal / factor


MEASURED = ("peak_tracking_error_deg", "max_tracking_error_deg", "peak_bus_voltage_v", "max_bus_voltage_v")


def tick(blackboard, params):
    name = params.get("trajectory") or ""
    factor = float(params.get("time_factor") or PORTS["time_factor"]["default"])
    blackboard["last_trajectory"] = name
    blackboard["last_time_factor"] = factor
    robot = params.get("robot")
    if robot is None:
        return "SUCCESS"
    from robot_skills.skills.leaves.verify_collision_scene import scene_reference_current

    for key in MEASURED:
        blackboard.pop(key, None)
    verified = blackboard.get("verified_collision_scene")
    if verified and verified != blackboard.get("collision_scene_id"):
        blackboard.pop("verified_collision_scene", None)
        return "FAILURE"
    if verified and not scene_reference_current(blackboard, robot):
        return "FAILURE"
    result = robot.execute_joint_trajectory(name, factor)
    if verified and not scene_reference_current(blackboard, robot):
        return "FAILURE"
    for key in MEASURED:
        if result.get(key) is not None:
            blackboard[key] = result[key]
    return "SUCCESS" if result.get("ok") else "FAILURE"
