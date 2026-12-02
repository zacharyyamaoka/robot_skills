"""Plan where to put what the hand holds after a fault: `plan_place(start, plan)` -> a trajectory from that start (at
rest) to the attempt's place, opening there, or the planner's refusal.

A forward pass behind the `plan_place` part: the first tick hands the inputs over, later ticks poll, a halt cancels.
SUCCESS with the motion on `place`; FAILURE with the reason on `plan_result`. A cell that binds no `plan_place` fails
at once with `no_place_planner` (the run then ends `object_in_hand`, ruling R20's one recovery that cannot be done).

WHY (Zach, 2026-12-02, ruling R20: "you just deal with it, and then the behavior tree just keeps on ticking"; the
hand-rolled loop: "a cancelled loop must never drop or keep what it holds"; dispatcher ruling R21: a lift-drop cell
binds "release where it is"): after an abort or a trip with an object in the jaw, Recover places it before ready.
"""

ID = "PlanPlace"
KIND = "action"
USES = ("plan_place", "events")
PORTS = {
    "start": {"type": "StartState", "description": "where the arm is held: the controller's hold, from the next tick"},
    "plan": {"type": "PlanBundle", "description": "the attempt whose object is in the hand"},
    "place": {"type": "ReadyMotion", "direction": "output", "description": "the trajectory that places it"},
    "plan_result": {"type": "PlanResult", "direction": "output", "description": "ok, or why the planner refused"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_msgs.manipulation import PlanFailure, PlanResult
    from robot_skills.pick_loop.bt_parts import take_parts
    from robot_skills.skills.leaves._forward_pass import PENDING, planned, poll

    try:
        take_parts(params, USES[:1])
    except LookupError:
        return "FAILURE", {"plan_result": PlanResult(
            failure=PlanFailure.INVALID_REQUEST,
            message="no_place_planner: the cell binds no plan_place, so a held object cannot be placed")}
    start = params.get("start")
    if start is None and PENDING not in params["memory"]:
        return "FAILURE"
    outcome = poll(params, USES, ID, start=start, plan=params.get("plan"))
    if outcome is None:
        return "RUNNING"
    place, result = planned(outcome)
    if place is None:
        return "FAILURE", {"plan_result": result}
    return "SUCCESS", {"place": place, "plan_result": result}


def halt(blackboard, params):
    from robot_skills.skills.leaves._forward_pass import cancel

    cancel(params, USES, ID)
