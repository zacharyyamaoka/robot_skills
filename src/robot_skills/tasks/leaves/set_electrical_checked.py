"""Mark the electrical warm-up passed. Run only after the whole speed ramp succeeded."""

ID = "SetElectricalChecked"
KIND = "action"
PORTS = {}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    blackboard["electrical_checked"] = True
    return "SUCCESS"
