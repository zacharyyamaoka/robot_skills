"""Is no loop fault waiting for recovery? SUCCESS when `fault` holds nothing.

The planning period writes `{recover_fault}`: the oldest fault the control loop reported (a write refused, a tree
that raised, planning stalled) that the planning tree has not cleared yet. A pick goes on only while there is none;
otherwise Recover runs (Zach, 2026-12-02, ruling R20: "whenever there is a failure or something, that's fine. You just
deal with it, and then the behavior tree just keeps on ticking").
"""

ID = "NoFault"
KIND = "condition"
USES = ()
PORTS = {
    "fault": {"type": "LoopFault", "description": "the oldest fault not cleared yet; unset when there is none"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    return "SUCCESS" if params.get("fault") is None else "FAILURE"
