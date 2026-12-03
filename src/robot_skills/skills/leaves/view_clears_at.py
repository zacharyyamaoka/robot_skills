"""Will the arm be out of the camera's view within `within_s` of now, and stay out? SUCCESS with that loop time on
`clear_at_s`, for TriggerCamera to capture at.

The time is the active segment's own planned clear time read on the loop clock, or now when the controller is done
on a segment that ends at ready; FAILURE with no active segment, while a switch is pending (the arm moves again), and
while the clear time is further ahead than `within_s`. At `within_s` 0 it answers exactly what ViewIsClear answers.

WHY a lead (Zach, 2026-12-02: "the most accurate thing is like the JTC sending a trigger to the camera when it knows
its passing a certain point"; TWO_LOOPS.md 3.4): the planning loop ticks slower than the control loop, so it arms the
photo for the clear instant ahead of it, and the camera captures the first frame at or after that stamp.

`handed_down` (thread planning only) names a primary the planning tree handed down that the controller does not yet
name; it is treated exactly as a pending segment: FAILURE. Unset or empty (the unsplit tree): no effect.
WHY (ruling R24, dispatcher 2026-12-03, on Zach's R18 "N = 1 must reproduce the single-loop behaviour exactly",
2026-12-02): between the hand-down and the control loop's submit the arm is about to move into the view.
"""

ID = "ViewClearsAt"
KIND = "action"
REACTIVE = True
USES = ()
PORTS = {
    "jtc": {"type": "JtcStatus", "description": "the controller's status as the loop published it before this tick"},
    "executing": {"type": "Executing", "description": "the segments the controller names as active and pending"},
    "handed_down": {"type": "string", "default": "",
                    "description": "a primary handed down that the controller does not yet name; empty when none"},
    "within_s": {"type": "double", "default": "0",
                 "description": "how far ahead of now the clear time may be: the planning loop's lead"},
    "clear_at_s": {"type": "double", "direction": "output", "description": "the loop time the view clears"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules

    from robot_skills.pick_loop.bt_handoff import names

    jtc = params.get("jtc")
    handed_down = params.get("handed_down")
    if handed_down and not names(params.get("executing"), str(handed_down)):
        return "FAILURE"  # handed down, not yet submitted: as a pending switch, the arm moves again
    clear_at_s = rules.view_clear_at_s(jtc, params.get("executing"))
    if clear_at_s is None:
        return "FAILURE"
    within_s = rules.number(params.get("within_s"), 0.0)
    if clear_at_s - jtc.stamp_s > within_s + rules.CROSSING_TOLERANCE_S:
        return "FAILURE"
    return "SUCCESS", {"clear_at_s": clear_at_s}
