"""Is this decision point of this bundle already decided? Reads the latch: (bundle id, point) is in the outcome.

`point="start"` is the latch against handing a bundle to the controller twice.

WHY the latch is a port value (Zach, 2026-12-02: the fast subtree is described as a mini behaviour tree, and how
it is executed is an implementation choice): nothing under ExecuteGraspMotion remembers, so it can be halted and
re-entered on any tick, or compiled to a flat table.
"""

ID = "Decided"
KIND = "condition"
USES = ()
PORTS = {
    "outcome": {"type": "PickOutcome",
                "description": "the latch: which bundle is open, which points are decided, how it ended"},
    "plan": {"type": "PlanBundle", "description": "the pick bundle"},
    "point": {"type": "string", "description": "start, bottom, top or release"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules

    done = rules.decided(params.get("outcome"), params.get("plan"), params.get("point"))
    return "SUCCESS" if done else "FAILURE"
