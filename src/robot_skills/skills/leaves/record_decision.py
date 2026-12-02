"""Record one decision of a pick with the run's records (the `events` part): the grasp verdict at that point, the
reaction the controller accepted, and how the latch stands.

It writes nothing a tree reads and changes no answer: the trees decide on `outcome` and `history`, which are on
ports. Always SUCCESS (FAILURE only with no bundle on its port).

WHY a part the leaf names (Zach, 2026-12-02, ruling R6: the recording leaves declare where their rows go): the
wiring table says which recorder that is, so a view can draw the line and a run can swap it.
"""

ID = "RecordDecision"
KIND = "action"
REACTIVE = True
USES = ("events",)
PORTS = {
    "plan": {"type": "PlanBundle", "description": "the bundle this decision point belongs to"},
    "point": {"type": "string", "description": "bottom, top, release, cancel or lost"},
    "grasp_status": {"type": "GraspStatus", "description": "the grasp monitor's verdict of this period"},
    "reaction": {"type": "Reaction", "description": "the reaction submitted at this point, if any"},
    "submission": {"type": "Submission", "description": "the controller's answer to this point's submit"},
    "outcome": {"type": "PickOutcome",
                "description": "the latch: which bundle is open, which points are decided, how it ended"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop.bt_parts import take_parts

    plan = params.get("plan")
    if plan is None:
        return "FAILURE"
    (events,) = take_parts(params, USES)
    events.decision(plan, params.get("point"), params.get("grasp_status"), params.get("reaction"),
                    params.get("submission"), params.get("outcome"), float(params["now_s"]))
    return "SUCCESS"
