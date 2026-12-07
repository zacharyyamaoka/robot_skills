"""Home the robot, then mark it homed.

Finds each joint's reference position the robot's own way (index pulse, hard stop, absolute encoder) and sets
`homed` true. The first homing also starts the arm's zero generation (`zero_generation` 1, `homed_at_s` when it began);
a later homing keeps both unless ClearCameraCalibration finds the zero moved (skills/calibrate/validity.py's WHY).

With a robot attached (`params["robot"]`, real-time mode), calls `robot.home()` and waits for its explicit True verdict.
"""

ID = "Home"
KIND = "action"
PORTS = {}
MOCK_DURATION_S = 15.0


def tick(blackboard, params):
    robot = params.get("robot")
    # WHY a receipt can be truthy even when its measured homed verdict is false.
    if robot is not None and robot.home() is not True:
        return "FAILURE"
    blackboard["homed"] = True
    if blackboard.get("zero_generation") is None:
        clock = getattr(robot, "clock_s", None)
        blackboard["zero_generation"] = 1
        blackboard["homed_at_s"] = float(clock()) if callable(clock) else float(params.get("now_s") or 0.0)
    return "SUCCESS"
