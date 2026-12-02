"""Where the next trajectory starts when the arm is at rest: the controller's hold, from the next tick.

SUCCESS only when the controller is done with nothing pending (never after an abort); the start goes to its port.
It asks the controller one thing, "what are you commanding now", and changes nothing.

WHY the hold and not the measured arm (the hand-rolled loop, 2026-12-01): a servoed arm under gravity sits a few
mrad off the point the controller holds, and a plan started from the measured joints made the command jump by that
sag.
"""

ID = "StartFromRest"
KIND = "action"
REACTIVE = True
USES = ("jtc",)
PORTS = {
    "jtc": {"type": "JtcStatus", "description": "the controller's status as the loop published it before this tick"},
    "executing": {"type": "Executing", "description": "the segments the controller names as active and pending"},
    "start": {"type": "StartState", "direction": "output", "description": "the controller's hold, from the next tick"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules
    from robot_skills.pick_loop.bt_parts import take_parts

    (controller,) = take_parts(params, USES)
    start = rules.start_from_rest(params.get("jtc"), params.get("executing"),
                                  predicted_state=controller.predicted_state,
                                  joint_names=controller.trajectory.joint_names)
    if start is None:
        return "FAILURE"
    return "SUCCESS", {"start": start}
