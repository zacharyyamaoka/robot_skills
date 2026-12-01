"""Is the robot faulted?

Succeeds when the robot is in a fault it must recover from before running anything: a motor controller fault, a stop
in a singularity, a script that crashed mid-motion. With a robot attached that can tell (`robot.is_faulted()`), the
robot's answer also raises the blackboard's `faulted`; otherwise the blackboard alone decides (a script that raised
inside `preflight` writes `faulted` = true when it saves the state, so the next launch recovers first).
"""

ID = "IsFaulted"
KIND = "condition"
PORTS = {}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    robot = params.get("robot")
    is_faulted = getattr(robot, "is_faulted", None)
    if callable(is_faulted) and is_faulted():
        blackboard["faulted"] = True
    return "SUCCESS" if blackboard.get("faulted") is True else "FAILURE"
