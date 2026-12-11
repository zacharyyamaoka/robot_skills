"""Is the robot homed?

A cached home remains usable while the driver’s optional independent reference check agrees.
"""

ID = "IsHomed"
KIND = "condition"
PORTS = {}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    if blackboard.get("homed") is not True:
        return "FAILURE"
    verify = getattr(params.get("robot"), "homing_reference_valid", None)
    if verify is not None and verify() is not True:
        blackboard["homed"] = False
        return "FAILURE"
    return "SUCCESS"
