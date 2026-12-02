"""Build the pick's waypoints: `build_waypoints(grasp, start)` -> the legs of the pick (approach, descend, close,
lift, then carry, release, return), or the planner's refusal.

A forward pass behind the `build_waypoints` part: the first tick hands the inputs over, later ticks poll, a halt
cancels. SUCCESS with the waypoints; FAILURE with the reason on `plan_result` (no IK for the grasp, an unknown
place...). A call that failed is `PlanResult(CRASH)`.

WHY its own step (Zach, 2026-12-02: "generate WaypointTrajectory from robot pose ..., to an offset point above the
grasp pose, to the grasp pose"): each step of planning is a function on a port, so a refusal says which step.
"""

ID = "BuildWaypoints"
KIND = "action"
USES = ("build_waypoints", "events")
PORTS = {
    "grasp": {"type": "GraspCandidate", "description": "the grasp to pick"},
    "start": {"type": "StartState", "description": "where and when the next trajectory starts"},
    "waypoints": {"type": "PickWaypoints", "direction": "output", "description": "the pick as legs, before timing"},
    "plan_result": {"type": "PlanResult", "direction": "output", "description": "ok, or why the planner refused"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.skills.leaves._forward_pass import PENDING, planned, poll

    grasp = params.get("grasp")
    if grasp is None and PENDING not in params["memory"]:
        return "FAILURE"
    outcome = poll(params, USES, ID, grasp=grasp, start=params.get("start"))
    if outcome is None:
        return "RUNNING"
    waypoints, result = planned(outcome)
    if waypoints is None:
        return "FAILURE", {"plan_result": result}
    return "SUCCESS", {"waypoints": waypoints, "plan_result": result}


def halt(blackboard, params):
    from robot_skills.skills.leaves._forward_pass import cancel

    cancel(params, USES, ID)
