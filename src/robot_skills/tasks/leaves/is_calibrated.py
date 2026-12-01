"""Is the robot calibrated?

Succeeds when the blackboard says `calibrated` is true. Ongoing diagnostics may set it back to false at any time when
they decide more calibration is needed; this check is what lets the tree notice.
"""

ID = "IsCalibrated"
KIND = "condition"
PORTS = {}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    return "SUCCESS" if blackboard.get("calibrated") is True else "FAILURE"
