"""Is this decision point of the bundle due? The segment that owns it (bottom, top: the primary; release: the place)
is the controller's ACTIVE one and its clock reaches the decision time within `lead_ticks` control periods.

Level, not edge: an overdue decision is still due; `Decided` in front of it is what makes a row fire once.

WHY `lead_ticks="1"` decides on the tick before the crossing (Zach, 2026-12-02: a decision never costs a tick of
timing error): the trajectory submitted on this tick for exactly that time is switched to by this period's
controller step.
"""

ID = "DecisionDue"
KIND = "condition"
USES = ()
PORTS = {
    "plan": {"type": "PlanBundle", "description": "the pick bundle"},
    "point": {"type": "string", "description": "bottom, top or release"},
    "jtc": {"type": "JtcStatus", "description": "the controller's status as the loop published it before this tick"},
    "lead_ticks": {"type": "int", "default": "1",
                   "description": "1 = the tick whose controller step crosses the time; 0 = once crossed"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules

    due = rules.decision_due(params.get("plan"), params.get("point"), params.get("jtc"), params.get("lead_ticks"))
    return "SUCCESS" if due else "FAILURE"
