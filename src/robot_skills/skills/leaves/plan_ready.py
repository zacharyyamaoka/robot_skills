"""Plan the way to ready: `plan_ready(start, executing)` -> a trajectory from that start that ends at rest at ready,
or the planner's refusal.

A forward pass behind the `plan_ready` part: the first tick hands the inputs over, later ticks poll, a halt cancels.
SUCCESS with the ready motion; FAILURE with the reason on `plan_result`. A call that failed is `PlanResult(CRASH)`.

WHY (Zach, 2026-12-02: "If robot in camera view, Go to ready (and move out of view as fast as possible on the
way)").
"""

ID = "PlanReady"
KIND = "action"
USES = ("plan_ready", "events")
PORTS = {
    "start": {"type": "StartState", "description": "where and when the trajectory starts"},
    "executing": {"type": "Executing", "description": "the segments the controller names as active and pending"},
    "ready": {"type": "ReadyMotion", "direction": "output", "description": "the trajectory to ready and its start"},
    "plan_result": {"type": "PlanResult", "direction": "output", "description": "ok, or why the planner refused"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.skills.leaves._forward_pass import PENDING, planned, poll

    start = params.get("start")
    if start is None and PENDING not in params["memory"]:
        return "FAILURE"
    outcome = poll(params, USES, ID, start=start, executing=params.get("executing"))
    if outcome is None:
        return "RUNNING"
    ready, result = planned(outcome)
    if ready is None:
        return "FAILURE", {"plan_result": result}
    return "SUCCESS", {"ready": ready, "plan_result": result}


def halt(blackboard, params):
    from robot_skills.skills.leaves._forward_pass import cancel

    cancel(params, USES, ID)
