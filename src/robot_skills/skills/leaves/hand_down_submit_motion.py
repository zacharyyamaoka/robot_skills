"""The planning-side body of `SubmitMotion` (TWO_LOOPS.md 2.1): the control loop ticks the subtree itself; this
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

ID = "HandDownSubmitMotion"
KIND = "action"
USES = ("handoff",)
PORTS = {
    "motion": {"type": "", "description": "a ready motion (or any motion with a segment and a start)", "hands_down": True},
    "from_rest": {"type": "bool", "description": "true: start from the controller's hold on the next tick", "hands_down": True},
    "after_abort": {"type": "bool", "description": "true: a start from rest may also go to a controller holding after an abort", "hands_down": True},
    "jtc": {"type": "JtcStatus", "description": "the controller's status as the loop published it before this tick"},
    "state": {"type": "JointState", "description": "measured joints of this period"},
    "executing": {"type": "Executing", "description": "the segments the controller names as active and pending"},
    "submission": {"type": "Submission", "description": "the controller's answer to the last submit"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop.bt_handoff import hand_down_tick
    from robot_skills.pick_loop.bt_parts import take_parts

    (handoff,) = take_parts(params, USES)
    return hand_down_tick(params, "SubmitMotion", PORTS, handoff)


def halt(blackboard, params):
    from robot_skills.pick_loop.bt_handoff import hand_down_halt

    hand_down_halt(params)
