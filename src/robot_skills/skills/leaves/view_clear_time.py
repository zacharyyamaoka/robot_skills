"""Fill in from when the arm stays out of the camera's view on this motion: `view_clear_time(motion)` -> the same
motion with its view-clear time.

A forward pass behind the `view_clear_time` part: the first tick hands the motion over, later ticks poll, a halt
cancels. With `enabled` false the part is not called and the motion stays as it is (no clear time: the view counts
as clear only at rest at ready). FAILURE when there is no motion or the call failed.

WHY the view check is its own function in the tree (Zach, 2026-12-02: "Take camera photo (as soon as robot is no
longer in the camera view)"): it used to be set on the planner from outside and built inside it; here a cell swaps
it in the wiring table without touching a planner.
"""

ID = "ViewClearTime"
KIND = "action"
USES = ("view_clear_time", "events")
PORTS = {
    "motion": {"type": "", "direction": "inout", "description": "a planned pick or a ready motion"},
    "enabled": {"type": "bool", "default": "true", "argument": False,
                "description": "false: the motion keeps no view-clear time and the part is not called"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules
    from robot_skills.skills.leaves._forward_pass import PENDING, poll

    motion = params.get("motion")
    if not rules.truthy(params.get("enabled")):
        return "SUCCESS" if motion is not None else "FAILURE"
    if motion is None and PENDING not in params["memory"]:
        return "FAILURE"
    outcome = poll(params, USES, ID, motion=motion)
    if outcome is None:
        return "RUNNING"
    if outcome.error or outcome.value is None:
        return "FAILURE"
    return "SUCCESS", {"motion": outcome.value}


def halt(blackboard, params):
    from robot_skills.skills.leaves._forward_pass import cancel

    cancel(params, USES, ID)
