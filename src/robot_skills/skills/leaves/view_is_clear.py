"""Is the arm out of the camera's view, and will it stay out?

True when the active segment's own planned clear time has passed on the controller's clock, or when the controller
is done on a segment that ends at ready. False with no active segment, and while a switch is pending (the arm is
about to move again). This is the hand-rolled loop's view-clear flag as a present-tense reading of two ports.

WHY the planned time and not a measured pose check (Zach, 2026-12-02: "Take camera photo (as soon as robot is no
longer in the camera view)"; conditions are pure predicates over ports): the view check on a measured pose costs
0.8 ms, four times what a tick may spend inline; the plan already says from when the arm stays clear.
"""

ID = "ViewIsClear"
KIND = "condition"
USES = ()
PORTS = {
    "jtc": {"type": "JtcStatus", "description": "the controller's status as the loop published it before this tick"},
    "executing": {"type": "Executing", "description": "the segments the controller names as active and pending"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules

    return "SUCCESS" if rules.view_is_clear(params.get("jtc"), params.get("executing")) else "FAILURE"
