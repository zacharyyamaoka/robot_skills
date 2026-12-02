"""Drop the trajectory waiting in the controller, if it is this bundle's primary (by name).

SUCCESS only when it was and the controller dropped it: `executing` then has nothing pending. A pending re-attempt
has another name and is left alone. The active trajectory is never touched.
"""

ID = "CancelPending"
KIND = "action"
REACTIVE = True
USES = ("jtc",)
PORTS = {
    "plan": {"type": "PlanBundle", "description": "the pick bundle whose queued primary may be dropped"},
    "jtc": {"type": "JtcStatus", "description": "the controller's status as the loop published it before this tick"},
    "executing": {"type": "Executing", "direction": "inout",
                  "description": "the segments the controller names as active and pending"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules
    from robot_skills.pick_loop.bt_parts import take_parts

    executing = params.get("executing")
    if not rules.cancels_pending(params.get("plan"), params.get("jtc"), executing):
        return "FAILURE"
    (controller,) = take_parts(params, USES)
    if not controller.cancel_pending():
        return "FAILURE"
    return "SUCCESS", {"executing": rules.after_cancel(executing)}
