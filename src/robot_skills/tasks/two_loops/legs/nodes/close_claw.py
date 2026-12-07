"""Close the claw on the open attempt's item: the control tree's own action node for the close leg.

When the open attempt's next leg is its close (two_loops_legs.next_leg), the close is handed to the controller as a
leg of its own - the claw driven to its close target under its cap while the arm holds at the grasp, one control
period at a time - and the grasp monitor's verdict on it decides the branch after it. SUCCESS when the controller took
it or when the next leg is not a close; FAILURE with the refusal on `submission`.

WHY an action node of its own (the lane brief of 2026-12-06): the close and the release are commands the control tree
gives, never steps hidden inside one played attempt.
"""

ID = "CloseClaw"
KIND = "action"
REACTIVE = True
USES = ("jtc",)
PORTS = {
    "plan": {"type": "PlanBundle", "description": "the attempt whose legs these are (its primary carries them)"},
    "jtc": {"type": "JtcStatus", "description": "the controller's status as the loop published it before this tick"},
    "state": {"type": "JointState", "description": "measured joints of this period"},
    "grasp_status": {"type": "GraspStatus", "description": "the grasp monitor's verdict of this period"},
    "submission": {"type": "Submission", "direction": "output", "description": "the controller's answer to the leg's submit"},
}
MOCK_DURATION_S = 0.0
KINDS = ("close",)


def tick(blackboard, params):
    from robot_skills.pick_loop.bt_parts import take_parts
    from robot_skills.pick_loop.bt_types import SubmitAnswer
    from robot_skills.tasks import two_loops_legs as legs

    plan = params.get("plan")
    if plan is None or not legs.legs_of(plan):
        return "SUCCESS"
    (controller,) = take_parts(params, USES)
    done, live, refused = controller.leg_state(plan.primary.name)
    leg = legs.next_leg(legs.legs_of(plan), done, live, params.get("grasp_status"), refused=refused)
    if leg is None or leg.kind not in KINDS:
        return "SUCCESS"
    answer = SubmitAnswer.of(controller.submit(leg, at_s=None, name=plan.primary.name, measured=params.get("state")))
    return ("SUCCESS" if answer.accepted else "FAILURE"), {"submission": answer}
