"""Does the controller still have this bundle? Its active or pending segment is the bundle's primary or its place.

False means the controller dropped it (an abort, a replaced pending trajectory): the reaction table then closes the
attempt as lost instead of waiting on a pick that will never run.
"""

ID = "PlanActive"
KIND = "condition"
USES = ()
PORTS = {
    "plan": {"type": "PlanBundle", "description": "the pick bundle"},
    "executing": {"type": "Executing", "description": "the segments the controller names as active and pending"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules

    return "SUCCESS" if rules.plan_active(params.get("plan"), params.get("executing")) else "FAILURE"
