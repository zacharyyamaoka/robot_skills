"""Does this start lie on the plan's primary, before its stage `point` begins?

A stop asks it with `point="close"`: a turn-back to ready may take over only while nothing can be in the hand, and
what is tested is the switch time itself (the start's time on the primary's clock), before anything is planned.
"""

ID = "StartsBefore"
KIND = "condition"
USES = ()
PORTS = {
    "start": {"type": "StartState", "description": "where and when the next trajectory starts"},
    "plan": {"type": "PlanBundle", "description": "the pick bundle"},
    "point": {"type": "string", "description": "a stage of the primary: close"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules

    before = rules.starts_before(params.get("start"), params.get("plan"), params.get("point"))
    return "SUCCESS" if before else "FAILURE"
