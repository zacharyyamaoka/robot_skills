"""Invoke the deployment's Recover to Ready skill and wait for its measured verdict."""

ID = "RecoverToReady"
KIND = "action"
PORTS = {}
MOCK_DURATION_S = 20.0


def tick(blackboard, params):
    robot = params.get("robot")
    if robot is not None:
        recover = getattr(robot, "recover_to_ready", None)
        if not callable(recover):
            blackboard["last_error"] = "RecoverToReady: the robot driver has no recover_to_ready()"
            return "FAILURE"
        if recover() is not True:
            blackboard["last_error"] = "RecoverToReady: recovery did not report measured Ready"
            return "FAILURE"
    return "SUCCESS"
