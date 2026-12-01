"""Home the robot, then mark it homed.

Finds each joint's reference position the robot's own way (index pulse, hard stop, absolute encoder) and sets
`homed` true.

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
    return "SUCCESS"
