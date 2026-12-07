"""Submit the open attempt's next MOTION or HOLD leg to the controller: the control tree commands each leg itself.

The next leg is `two_loops_legs.next_leg`: nothing while a leg is live; else the first leg not done whose `when` holds
(after the close, this period's grasp verdict picks the held or the empty branch; after a refused gate, the refused
branch). A close or a release is not this leaf's (CloseClaw, ReleaseClaw). SUCCESS when it submitted a leg the
controller took, or when there was nothing of its kind to submit; FAILURE with the refusal on `submission`.

WHY (the lane brief of 2026-12-06, Zach's end state: one pick program, the HardwareInterface the only sim / real
difference): every motion the controller plays is a leg the control tree handed it, never a whole attempt played
behind its back.
"""

ID = "SubmitLeg"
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
KINDS = ("motion", "hold")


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
