"""Does the robot have a camera it can calibrate? Succeeds when the driver has `calibrate_camera()`.

PreflightCheck asks this only when the script declared it uses the camera, so a FAILURE here means the script wants a
camera the hardware does not have: the check stops (NotReady) instead of running the script blind. A dry run (no
robot) pretends the declared camera exists, so the template shows the whole path.
"""

ID = "HasCamera"
KIND = "condition"
PORTS = {}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    robot = params.get("robot")
    if robot is None or callable(getattr(robot, "calibrate_camera", None)):
        return "SUCCESS"
    blackboard["last_error"] = "the script uses the camera, but this robot has no camera (no calibrate_camera())"
    return "FAILURE"
