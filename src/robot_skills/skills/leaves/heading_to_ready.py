"""Is the arm on its way to ready, or resting there? The controller's pending segment, else its active one, ends at
ready.

It reads `executing`, which a submit made earlier in the same tick has already updated, so a tree that just sent the
arm to ready sees it here at once.
"""

ID = "HeadingToReady"
KIND = "condition"
USES = ()
PORTS = {
    "executing": {"type": "Executing", "description": "the segments the controller names as active and pending"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules

    return "SUCCESS" if rules.heading_to_ready(params.get("executing")) else "FAILURE"
