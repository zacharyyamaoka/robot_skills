"""Did the planner refuse with one of these reasons? `codes` is a comma list of robot_msgs PlanFailure names.

WHY (Zach, 2026-12-02: "if plan fails, return PlanFailed with reason"; outcomes are data, not just FAILURE): the
tree branches on the reason. A refusal that is about the grasp takes the next ranked candidate; anything else is the
planner's own trouble and the same grasp is tried again.
"""

ID = "PlanFailedWith"
KIND = "condition"
USES = ()
PORTS = {
    "plan_result": {"type": "PlanResult", "description": "the planner's verdict on the last request"},
    "codes": {"type": "string", "description": "PlanFailure names, a comma list"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules

    failed = rules.plan_failed_with(params.get("plan_result"), params.get("codes"))
    return "SUCCESS" if failed else "FAILURE"
