"""Clear what the cell says is clearable after a fault: `clear(fault, jtc)` -> ClearVerdict.

A forward pass behind the `clear` part (the rig binds its in-session trip recovery; sim binds one that always
clears). SUCCESS when it cleared: the fault, if one was offered, goes to `cleared` and the planning period stops
offering it. FAILURE with the cell's reason on `refused` when it would not (the run then ends with that reason).
FAILURE with nothing written when the call itself failed (raised, timed out): Recover asks again on its next tick,
and the error is in the ledger's call record. RUNNING while the cell has not answered yet: a cell may take its time
(a bus that is not answering yet, a board still cooling under its hold), and the plant holds meanwhile.

WHY (Zach, 2026-12-02, ruling R20: "clear what the cell says is clearable ... What 'clear' means is the cell's hw:
the plant's own trips and guards are not relaxed or bypassed by this rule"): the tree only asks; the cell decides.
"""

ID = "ClearFault"
KIND = "action"
USES = ("clear", "events")
PORTS = {
    "fault": {"type": "LoopFault", "description": "the fault to clear; unset after a controller abort alone"},
    "jtc": {"type": "JtcStatus", "description": "the controller's status as the loop published it before this tick"},
    "cleared": {"type": "LoopFault", "direction": "output", "description": "the fault the cell cleared"},
    "refused": {"type": "string", "direction": "output", "description": "why the cell would not clear it"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.skills.leaves._forward_pass import poll

    fault = params.get("fault")
    outcome = poll(params, USES, ID, fault=fault, jtc=params.get("jtc"))
    if outcome is None:
        return "RUNNING"
    if outcome.error:
        # WHY not `refused` (Zach, 2026-12-02, ruling R20: "a function that raised or timed out ... never the end of
        # the run"): `refused` ends the run; only the cell saying no may end it
        return "FAILURE"
    verdict = outcome.value
    if not getattr(verdict, "cleared", False):
        return "FAILURE", {"refused": str(getattr(verdict, "reason", "") or "not_cleared")}
    return ("SUCCESS", {"cleared": fault}) if fault is not None else "SUCCESS"


def halt(blackboard, params):
    from robot_skills.skills.leaves._forward_pass import cancel

    cancel(params, USES, ID)
