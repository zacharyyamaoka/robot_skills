"""Is the joint trajectory controller in one of these states? `status` is one of running, done, aborted, or a comma
list ("running,done" = healthy).

Reads the controller's status as the owner loop published it before this tick, so every condition of one tick sees
the same instant. Unset fails.
"""

ID = "JtcIs"
KIND = "condition"
USES = ()
PORTS = {
    "jtc": {"type": "JtcStatus", "description": "the controller's status as the loop published it before this tick"},
    "status": {"type": "string", "description": "one status or a comma list: running, done, aborted"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules

    return "SUCCESS" if rules.jtc_is(params.get("jtc"), params.get("status")) else "FAILURE"
