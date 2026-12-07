"""The open attempt's leg that owns decision `point` has finished (the close owns "bottom", the lift "top", the
release "release", a refused gate's leg home "refused"): the decision is due. Level, not edge: `Decided` in front of it
makes a row fire once.

WHY a finished leg and not the controller's clock (the lane brief of 2026-12-06): a close ends when the claw stalls or
reaches its target, not at a planned second, and the verdict is only known once it has ended.
"""

ID = "LegDone"
KIND = "condition"
USES = ("jtc",)
PORTS = {
    "plan": {"type": "PlanBundle", "description": "the attempt whose legs these are"},
    "point": {"type": "string", "description": "bottom, top, release or refused"},
    "jtc": {"type": "JtcStatus", "description": "the controller's status as the loop published it before this tick"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop.bt_parts import take_parts
    from robot_skills.tasks import two_loops_legs as legs

    plan, point = params.get("plan"), str(params.get("point") or "")
    owners = [leg for leg in legs.legs_of(plan) if getattr(leg, "point", "") == point] if plan is not None else []
    if not owners:
        return "FAILURE"
    (controller,) = take_parts(params, USES)
    done, _live, _refused = controller.leg_state(plan.primary.name)
    return "SUCCESS" if any(leg.role in set(done) for leg in owners) else "FAILURE"
