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


def homing_time_s(clock, now_s) -> float | None:
    """When this zero generation began: the robot's clock, else the tree's now_s, else None - never epoch 0.0.

    WHY fail closed (homing-fixes round 2, 2026-12-10): IsBeltFeltFresh trusts touches stamped since `homed_at_s`; a missing
    clock stamped 0.0, so every belt touch ever recorded counted as made on this homing. None makes none fresh."""
    import math

    for value in ((clock() if callable(clock) else None), now_s):
        if value is not None and math.isfinite(float(value)):
            return float(value)
    return None


def tick(blackboard, params):
    robot = params.get("robot")
    # WHY a receipt can be truthy even when its measured homed verdict is false.
    if robot is not None and robot.home() is not True:
        return "FAILURE"
    blackboard["homed"] = True
    if blackboard.get("zero_generation") is None:
        clock = getattr(robot, "clock_s", None)
        blackboard["zero_generation"] = 1
        blackboard["homed_at_s"] = homing_time_s(clock, params.get("now_s"))
    return "SUCCESS"
