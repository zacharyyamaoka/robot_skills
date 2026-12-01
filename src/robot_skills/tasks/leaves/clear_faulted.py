"""Mark the robot no longer faulted, once recovery (or homing after a power cycle) has brought it back."""

ID = "ClearFaulted"
KIND = "action"
PORTS = {}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    blackboard["faulted"] = False
    blackboard.pop("last_error", None)
    return "SUCCESS"
