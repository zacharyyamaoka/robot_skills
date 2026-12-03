"""Is the fault waiting for recovery this kind? SUCCESS when `fault` is set and its reason (or its kind) is one of
`reason`, a comma list. Unset fails.

A refused write's reason is what the plant named: `watchdog` for a board whose command watchdog latched (moteus mode
11, "timeout": no command reached it within its watchdog, so it stopped and refuses commands until one stop resets
it), `wrist_tracking`, `bus_timeout`, `off_ready`, `over_temperature`, `boards_silent_at_start`,
`board_missing_reply` for the rig's other latched stops
(robot_skills.pick_loop.fault_kinds, which also maps the plant's words to them), `trip` for a plant trip that ends by
itself, or a rig's own words. Recover branches on it.

WHY (Zach, 2026-12-03, Daily Note "Add auto recovery": "If error on joint is watch dog, then 'reset' joint to clear
that away in a smart way and then return the status of the joints to like good, so the rest of the behaviour tree can
continue"): a watchdog trip has its own fast recovery, so the tree has to tell it apart from the other faults.
"""

ID = "FaultIs"
KIND = "condition"
USES = ()
PORTS = {
    "fault": {"type": "LoopFault", "description": "the oldest fault not cleared yet; unset when there is none"},
    "reason": {"type": "string", "description": "one reason or kind, or a comma list: watchdog, wrist_tracking, "
                                                "bus_timeout, off_ready, over_temperature, trip, write_refused, ..."},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    fault = params.get("fault")
    if fault is None:
        return "FAILURE"
    wanted = {word.strip() for word in str(params.get("reason") or "").split(",") if word.strip()}
    named = {str(getattr(fault, "reason", "") or ""), str(getattr(fault, "kind", "") or "")}
    return "SUCCESS" if wanted & named else "FAILURE"
