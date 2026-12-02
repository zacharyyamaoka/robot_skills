"""Time the waypoints into one joint trajectory: `generate_trajectory(waypoints, start, executing)` -> the whole
pick as a timed trajectory valid for that start, or the planner's refusal.

A forward pass behind the `generate_trajectory` part: the first tick hands the inputs over, later ticks poll, a halt
cancels. SUCCESS with the motion; FAILURE with the reason on `plan_result`. A call that failed is
`PlanResult(CRASH)`. `executing` goes along because a start on the move lies on a segment the controller is
running.

WHY the reason is a value (Zach, 2026-12-02: "Generate JointTrajectory from Waypoint trajectory - if plan fails,
return PlanFailed with reason").
"""

ID = "GenerateJointTrajectory"
KIND = "action"
USES = ("generate_trajectory", "events")
PORTS = {
    "waypoints": {"type": "PickWaypoints", "description": "the pick as legs, before timing"},
    "start": {"type": "StartState", "description": "where and when the next trajectory starts"},
    "executing": {"type": "Executing", "description": "the segments the controller names as active and pending"},
    "motion": {"type": "PlannedMotion", "direction": "output", "description": "the whole pick as one timed trajectory"},
    "plan_result": {"type": "PlanResult", "direction": "output", "description": "ok, or why the planner refused"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.skills.leaves._forward_pass import PENDING, planned, poll

    waypoints = params.get("waypoints")
    if waypoints is None and PENDING not in params["memory"]:
        return "FAILURE"
    outcome = poll(params, USES, ID, waypoints=waypoints, start=params.get("start"),
                   executing=params.get("executing"))
    if outcome is None:
        return "RUNNING"
    motion, result = planned(outcome)
    if motion is None:
        return "FAILURE", {"plan_result": result}
    return "SUCCESS", {"motion": motion, "plan_result": result}


def halt(blackboard, params):
    from robot_skills.skills.leaves._forward_pass import cancel

    cancel(params, USES, ID)
