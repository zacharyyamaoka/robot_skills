"""The open attempt has a leg live, or one still to command on this period's verdict: the body answers "still open"
while the arm flies the rest of an attempt the ledger has already closed (a miss's release and leg home).
"""

ID = "LegsLeft"
KIND = "condition"
USES = ("jtc",)
PORTS = {
    "plan": {"type": "PlanBundle", "description": "the attempt whose legs these are"},
    "jtc": {"type": "JtcStatus", "description": "the controller's status as the loop published it before this tick"},
    "grasp_status": {"type": "GraspStatus", "description": "the grasp monitor's verdict of this period"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop.bt_parts import take_parts
    from robot_skills.tasks import two_loops_legs as legs

    plan = params.get("plan")
    if plan is None or not legs.legs_of(plan):
        return "FAILURE"
    (controller,) = take_parts(params, USES)
    done, live, refused = controller.leg_state(plan.primary.name)
    if live:
        return "SUCCESS"
    return "SUCCESS" if legs.next_leg(legs.legs_of(plan), done, live, params.get("grasp_status"), refused=refused) is not None else "FAILURE"
