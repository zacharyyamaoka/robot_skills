"""Wait while the arm moves: RUNNING while the controller runs or has a trajectory waiting to start, SUCCESS once it
holds a finished trajectory with nothing waiting, FAILURE if it aborted.

It commands nothing and uses no part: it reads the controller's status as published before the tick, and
`executing`, which a submit made earlier in the same tick has already updated (so the tick that sends the arm off
does not read "holding").

WHY this is its own node (Zach, 2026-12-02, ruling R13: a reactive-profile subtree answers SUCCESS or FAILURE every
tick, never RUNNING): "still moving" stands behind the reaction table in a ReactiveSequence. The table is re-checked
every tick as the guard; this is the one child that is RUNNING.
"""

ID = "StillMoving"
KIND = "action"
USES = ()
PORTS = {
    "jtc": {"type": "JtcStatus", "description": "the controller's status as the loop published it before this tick"},
    "executing": {"type": "Executing", "description": "the segments the controller names as active and pending"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules

    jtc, executing = params.get("jtc"), params.get("executing")
    if jtc is None or jtc.status == "aborted":
        return "FAILURE"
    return "SUCCESS" if rules.at_rest(jtc, executing) else "RUNNING"
