"""The planning-side body of `TurnBack` (TWO_LOOPS.md 2.1): the control loop ticks the subtree itself; this
leaf hands its call site's ports down through the `handoff` part and mirrors the control loop's answer.

On its first tick it stages a request with a fresh id (kept in node memory) and stages it again every tick
until the up record answers it; then it answers that answer, once. RUNNING until then. A halt forgets the id: a request
already handed down still runs on the control side, and its late answer is never mirrored.
Its ports are the subtree's own, one for one; those marked `hands_down` go down with the request, the others are
the control loop's own values, which the planning period writes from the up record. It writes nothing.

WHY (Zach, 2026-12-02, ruling R18: "a subtree as a leaf that executes on a faster ticking tree"; "it kind of looks
like one continuous behavior tree if you expand it all"): the call site in the tree file is unchanged; only its body
is swapped at load, on the planning thread.
"""

ID = "HandDownTurnBack"
KIND = "action"
USES = ("handoff",)
PORTS = {
    "motion": {"type": "", "description": "the turn-back to ready, planned while the pick was still turnable", "hands_down": True},
    "jtc": {"type": "JtcStatus", "description": "the controller's status as the loop published it before this tick"},
    "state": {"type": "JointState", "description": "measured joints of this period"},
    "grasp_status": {"type": "GraspStatus", "description": "the grasp monitor's verdict of this period"},
    "executing": {"type": "Executing", "description": "the segments the controller names as active and pending"},
    "outcome": {"type": "PickOutcome", "description": "the latch: which bundle is open, which points are decided, how it ended"},
    "attempt": {"type": "PlanBundle", "description": "the bundle of the attempt now open: the plan, or the re-attempt a row switched to"},
    "submission": {"type": "Submission", "description": "the controller's answer to the last submit"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop.bt_handoff import hand_down_tick
    from robot_skills.pick_loop.bt_parts import take_parts

    (handoff,) = take_parts(params, USES)
    return hand_down_tick(params, "TurnBack", PORTS, handoff)


def halt(blackboard, params):
    from robot_skills.pick_loop.bt_handoff import hand_down_halt

    hand_down_halt(params)
