"""Where the next trajectory starts while the arm is still moving: the state the controller will be commanding at a
time on the running segment.

`at` chooses the time: `never` (plans start from rest only), `end` (where the active segment ends), `handover` (on a
place, the end of its release or the active clock plus the plan lead, whichever is later; never on a pick),
`now` (the active clock plus the plan lead: a stop's turn-back). FAILURE when the controller is not running, when a
switch is already pending, and when the time is at or past the segment's end (the arm stops first, then
StartFromRest). The lead is the slowest recent plan plus `lead_margin_s`.

WHY a start in the future (Zach, 2026-12-02: "generate WaypointTrajectory from robot pose (current pose if its done
or where it will finish if moving)"; a trajectory may be submitted to start at a future time): the plan is made
while the arm flies and the controller switches exactly at that time.
"""

ID = "StartOnTheMove"
KIND = "action"
REACTIVE = True
USES = ("jtc",)
PORTS = {
    "jtc": {"type": "JtcStatus", "description": "the controller's status as the loop published it before this tick"},
    "executing": {"type": "Executing", "description": "the segments the controller names as active and pending"},
    "plan_timing": {"type": "PlanTiming", "description": "recent plan latencies: the lead"},
    "at": {"type": "string", "description": "never, end, handover or now: the time on the running segment"},
    "lead_margin_s": {"type": "double", "default": "0.05", "description": "added to the slowest recent plan"},
    "start": {"type": "StartState", "direction": "output", "description": "the predicted state at that time"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules
    from robot_skills.pick_loop.bt_parts import take_parts

    (controller,) = take_parts(params, USES)
    start = rules.start_on_the_move(params.get("jtc"), params.get("executing"), params.get("plan_timing"),
                                    at=params.get("at"), lead_margin_s=params.get("lead_margin_s"),
                                    predicted_state=controller.predicted_state,
                                    joint_names=controller.trajectory.joint_names)
    if start is None:
        return "FAILURE"
    return "SUCCESS", {"start": start}
