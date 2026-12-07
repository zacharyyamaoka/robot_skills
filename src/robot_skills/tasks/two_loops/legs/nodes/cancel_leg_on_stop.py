"""A stop reaches the live leg: when the loop has asked the controller to stop (a stop file, the session's time cap,
an operator) and the open attempt still has a leg live or to come, cancel them - the controller holds where the arm is
measured, from this very period's command. SUCCESS when it cancelled; FAILURE when there was nothing to cancel.

WHY in the control tree (the lane brief of 2026-12-06: "A stop file, time_cap stop_requested or a trip reaches the
control tree within one control period and cancels the live leg (JTC cancel -> hold)"): the planning tree ticks at a
slower rate and its wind-down reaches the controller periods later; this row runs in the period the stop is first
seen, before that period's controller step.
"""

ID = "CancelLegOnStop"
KIND = "action"
REACTIVE = True
USES = ("jtc",)
PORTS = {
    "plan": {"type": "PlanBundle", "description": "the attempt whose legs these are"},
    "jtc": {"type": "JtcStatus", "description": "the controller's status as the loop published it before this tick"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop.bt_parts import take_parts
    from robot_skills.tasks import two_loops_legs as legs

    plan = params.get("plan")
    if plan is None or not legs.legs_of(plan):
        return "FAILURE"
    (controller,) = take_parts(params, USES)
    reason = str(getattr(controller, "stop_requested", "") or "")
    if not reason:
        return "FAILURE"
    return "SUCCESS" if controller.cancel_legs(plan.primary.name, reason) else "FAILURE"
