"""Mark the robot not homed.

Used after a power cycle: incremental joint positions may have been lost while the power was off, so the robot homes
again even though it remembers being homed before.
"""

ID = "ClearHomed"
KIND = "action"
PORTS = {}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    blackboard["homed"] = False
    # WHY scene clearance is tied to the referenced robot geometry.
    blackboard.pop("verified_collision_scene", None)
    return "SUCCESS"
