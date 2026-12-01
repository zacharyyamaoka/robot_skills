"""Is the robot warmed up?

Succeeds when the blackboard says `warmed_up` is true. Warmed up is binary: you are warmed up or you are not.
"""

ID = "IsWarmedUp"
KIND = "condition"
PORTS = {}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    return "SUCCESS" if blackboard.get("warmed_up") is True else "FAILURE"
