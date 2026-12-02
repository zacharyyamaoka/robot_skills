"""Did the pick end this way? `result` is one of pending, success, fail, cancelled, refused, stranded, or a comma
list. Unset fails.

"pending" = the attempt is still open. "refused" = the controller never accepted the primary. "stranded" = held at
the top of the lift and no place could be submitted.
"""

ID = "OutcomeIs"
KIND = "condition"
USES = ()
PORTS = {
    "outcome": {"type": "PickOutcome",
                "description": "the latch: which bundle is open, which points are decided, how it ended"},
    "result": {"type": "string",
               "description": "one result or a comma list: pending, success, fail, cancelled, refused, stranded"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules

    return "SUCCESS" if rules.outcome_is(params.get("outcome"), params.get("result")) else "FAILURE"
