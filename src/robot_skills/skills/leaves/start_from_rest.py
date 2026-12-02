"""Where the next trajectory starts when the arm is at rest: the controller's hold, from the next tick.

SUCCESS only when the controller is done with nothing pending (after an abort only with `after_abort`: Recover's
moves start from the abort hold); the start goes to its port. It reads "what are you commanding now" from the
prediction the loop froze on `{jtc}`, and never reaches the controller.

WHY the hold and not the measured arm (the hand-rolled loop, 2026-12-01): a servoed arm under gravity sits a few
mrad off the point the controller holds, and a plan started from the measured joints made the command jump by that
sag.

WHY the prediction on the snapshot and no part (Zach, 2026-12-02, ruling R18: planning is not in the control loop;
TWO_LOOPS.md P4): this leaf runs on the planning thread, while the control thread's tick replaces the controller's
state; the control period takes ONE `prediction()` and hands it up on `{jtc}`.
"""

ID = "StartFromRest"
KIND = "action"
REACTIVE = True
USES = ()
PORTS = {
    "jtc": {"type": "JtcStatus", "description": "the controller's status as the loop published it before this tick"},
    "executing": {"type": "Executing", "description": "the segments the controller names as active and pending"},
    "after_abort": {"type": "bool", "default": "false",
                    "description": "true: the hold after a controller abort counts as a rest (Recover's moves)"},
    "start": {"type": "StartState", "direction": "output", "description": "the controller's hold, from the next tick"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules

    jtc = params.get("jtc")
    prediction = getattr(jtc, "prediction", None)
    if prediction is None:
        return "FAILURE"
    start = rules.start_from_rest(jtc, params.get("executing"), predicted_state=prediction.predicted_state,
                                  joint_names=jtc.joint_names or None, after_abort=params.get("after_abort"))
    if start is None:
        return "FAILURE"
    return "SUCCESS", {"start": start}
