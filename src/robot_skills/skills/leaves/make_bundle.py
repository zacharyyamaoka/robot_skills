"""Cut a whole pick motion into what the controller is handed: the primary, at rest at the top of the lift, and the
rest of the motion as the place, the reaction to "held" there.

A motion that cannot be cut (it does not stop at the top of the lift) is refused as data: FAILURE with the reason on
`plan_result`.

WHY the cut (Zach, 2026-12-02: report and wait is safe by construction): a pick trajectory that runs through to the
bin carries an empty hand there when nobody reacts. Cut at the top, "submit nothing" always leaves the arm stopped
over the tray and the level above decides.
"""

ID = "MakeBundle"
KIND = "action"
REACTIVE = True
USES = ()
PORTS = {
    "grasp": {"type": "GraspCandidate", "description": "the grasp the motion picks"},
    "motion": {"type": "PlannedMotion", "description": "the whole pick as one timed trajectory"},
    "start": {"type": "StartState", "description": "where and when the motion starts"},
    "bundle": {"type": "PlanBundle", "direction": "output",
               "description": "the primary and the place that follows a held grasp"},
    "plan_result": {"type": "PlanResult", "direction": "output", "description": "ok, or why the motion was refused"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules

    grasp, motion, start = params.get("grasp"), params.get("motion"), params.get("start")
    if grasp is None or motion is None or start is None:
        return "FAILURE"
    bundle, result = rules.make_bundle(grasp, motion, start)
    if bundle is None:
        return "FAILURE", {"plan_result": result}
    return "SUCCESS", {"bundle": bundle, "plan_result": result}
