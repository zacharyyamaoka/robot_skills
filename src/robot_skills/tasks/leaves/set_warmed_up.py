"""Mark the robot warmed up.

Run only after a whole warm-up routine succeeded, so a warm-up that stops part-way never leaves the robot marked
warmed up.
"""

ID = "SetWarmedUp"
KIND = "action"
PORTS = {}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    blackboard["warmed_up"] = True
    return "SUCCESS"
