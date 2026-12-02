"""Will the arm be out of the camera's view within `within_s` of now, and stay out? SUCCESS with that loop time on
`clear_at_s`, for TriggerCamera to capture at.

The time is the active segment's own planned clear time read on the loop clock, or now when the controller is done
on a segment that ends at ready; FAILURE with no active segment, while a switch is pending (the arm moves again), and
while the clear time is further ahead than `within_s`. At `within_s` 0 it answers exactly what ViewIsClear answers.

WHY a lead (Zach, 2026-12-02: "the most accurate thing is like the JTC sending a trigger to the camera when it knows
its passing a certain point"; TWO_LOOPS.md 3.4): the planning loop ticks slower than the control loop, so it arms the
photo for the clear instant ahead of it, and the camera captures the first frame at or after that stamp.
"""

ID = "ViewClearsAt"
KIND = "action"
REACTIVE = True
USES = ()
PORTS = {
    "jtc": {"type": "JtcStatus", "description": "the controller's status as the loop published it before this tick"},
    "executing": {"type": "Executing", "description": "the segments the controller names as active and pending"},
    "within_s": {"type": "double", "default": "0",
                 "description": "how far ahead of now the clear time may be: the planning loop's lead"},
    "clear_at_s": {"type": "double", "direction": "output", "description": "the loop time the view clears"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules

    jtc = params.get("jtc")
    clear_at_s = rules.view_clear_at_s(jtc, params.get("executing"))
    if clear_at_s is None:
        return "FAILURE"
    within_s = rules.number(params.get("within_s"), 0.0)
    if clear_at_s - jtc.stamp_s > within_s + rules.CROSSING_TOLERANCE_S:
        return "FAILURE"
    return "SUCCESS", {"clear_at_s": clear_at_s}
