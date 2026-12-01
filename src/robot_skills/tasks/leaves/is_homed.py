"""Is the robot homed?

Succeeds when the blackboard says `homed` is true, i.e. the joint positions are known against their reference.
"""

ID = "IsHomed"
KIND = "condition"
PORTS = {}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    return "SUCCESS" if blackboard.get("homed") is True else "FAILURE"
