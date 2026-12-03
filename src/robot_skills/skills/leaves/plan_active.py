"""Does the controller still have this bundle? Its active or pending segment is the bundle's primary or its place.

False means the controller dropped it (an abort, a replaced pending trajectory): the reaction table then closes the
attempt as lost instead of waiting on a pick that will never run.

`ran="true"`: did the controller run this bundle? FAILURE only when it names another active segment and not this
bundle's (the bundle was at most queued behind it); with no active segment named it cannot tell and answers SUCCESS.
ControlTree's CloseOnFault asks it: a pick only queued when a fault comes was never an attempt (the ledger opens a row
when its primary is active), so it closes lost, not at the fault. WHY (dispatcher ruling R27, 2026-12-03: {history} counts every attempt the ledger
closes, and only those; Zach, 2026-12-02, ruling R20: every failure is a FAILURE with its reason).
"""

ID = "PlanActive"
KIND = "condition"
USES = ()
PORTS = {
    "plan": {"type": "PlanBundle", "description": "the pick bundle"},
    "executing": {"type": "Executing", "description": "the segments the controller names as active and pending"},
    "ran": {"type": "bool", "default": "false",
            "description": "true: did the controller run it (FAILURE only when another segment is active, not ours)"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules

    return "SUCCESS" if rules.plan_active(params.get("plan"), params.get("executing"),
                                           ran=rules.truthy(params.get("ran", False))) else "FAILURE"
