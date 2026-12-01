"""Forget that the electrical warm-up passed: after a power cycle, the next pre-flight check ramps again."""

ID = "ClearElectricalChecked"
KIND = "action"
PORTS = {}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    blackboard["electrical_checked"] = False
    return "SUCCESS"
