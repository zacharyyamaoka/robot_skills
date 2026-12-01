"""Mark the robot not warmed up.

Used when a warm-up no longer holds (a long rest) and at the start of a warm-up, so that a warm-up which fails
part-way leaves the robot cold.
"""

ID = "ClearWarmedUp"
KIND = "action"
PORTS = {}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    blackboard["warmed_up"] = False
    return "SUCCESS"
