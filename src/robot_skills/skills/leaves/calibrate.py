"""Calibrate the robot, then mark it calibrated.

A stub for now: real calibration is a large branch of its own (each part separately, then the combination) and will
become a subtree that replaces this leaf. The mock takes a minute and sets `calibrated` true.

With a robot attached (`params["robot"]`), calls `robot.calibrate()` and waits; False fails the leaf.
"""

ID = "Calibrate"
KIND = "action"
PORTS = {}
MOCK_DURATION_S = 60.0


def tick(blackboard, params):
    robot = params.get("robot")
    if robot is not None and not robot.calibrate():
        return "FAILURE"
    blackboard["calibrated"] = True
    return "SUCCESS"
