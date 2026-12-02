"""Plan what to do if the grasp misses, before anything moves:
`plan_contingencies(plan, ranked, history, max_attempts, view_clear)` -> the bundle with its reactions to an empty
hand at the two decision times.

A forward pass behind the `plan_contingencies` part: the first tick hands the inputs over, later ticks poll, a halt
cancels. `max_attempts` 0 (or unset) plans nothing beside the place, 1 a trajectory to ready, 2 a re-attempt on the
next ranked grasp with a ready trajectory beside it. SUCCESS with the bundle on its port; FAILURE when there is no
bundle or the call failed (the port keeps the bundle it had).

WHY ahead of time (Zach, 2026-12-02: "IN parralel you can also the plan a pick retry for the grasp/or you could do
that all at once before hand"): the reaction table only switches trajectories; a controller never plans.
"""

ID = "PlanContingencies"
KIND = "action"
USES = ("plan_contingencies", "events")
PORTS = {
    "plan": {"type": "PlanBundle", "direction": "inout", "description": "the bundle; comes back with its reactions"},
    "ranked": {"type": "RankedGrasps", "description": "the ranked list a re-attempt's grasp comes from"},
    "history": {"type": "PickHistory", "description": "the counts the trees decide on"},
    "max_attempts": {"type": "int", "description": "0 or unset: none; 1: ready; 2: a re-attempt and ready beside it"},
    "view_clear": {"type": "bool", "default": "true", "description": "reactions carry a view-clear time"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules
    from robot_skills.skills.leaves._forward_pass import PENDING, poll

    plan = params.get("plan")
    if plan is None and PENDING not in params["memory"]:
        return "FAILURE"
    outcome = poll(params, USES, ID, plan=plan, ranked=params.get("ranked"), history=params.get("history"),
                   max_attempts=int(rules.number(params.get("max_attempts"), 0.0)),
                   view_clear=rules.truthy(params.get("view_clear")))
    if outcome is None:
        return "RUNNING"
    if outcome.error or outcome.value is None:
        return "FAILURE"
    return "SUCCESS", {"plan": outcome.value}


def halt(blackboard, params):
    from robot_skills.skills.leaves._forward_pass import cancel

    cancel(params, USES, ID)
