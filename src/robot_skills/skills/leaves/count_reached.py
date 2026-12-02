"""Has a count reached its limit? Succeeds when `value + offset >= limit`.

A limit of 0 or less means no limit and is never reached (the hand-rolled loop's `max_picks=None`). `offset` lets a
tree ask about the pick in hand ("one more success would reach it": offset 1).
"""

ID = "CountReached"
KIND = "condition"
USES = ()
PORTS = {
    "value": {"type": "int", "description": "the count so far"},
    "limit": {"type": "int", "description": "0 or less = no limit: never reached"},
    "offset": {"type": "int", "default": "0", "description": "added to the count before comparing"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules

    reached = rules.count_reached(params.get("value"), params.get("limit"), params.get("offset"))
    return "SUCCESS" if reached else "FAILURE"
