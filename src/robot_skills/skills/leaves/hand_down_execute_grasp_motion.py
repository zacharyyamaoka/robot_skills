"""The planning-side body of `ExecuteGraspMotion` (TWO_LOOPS.md 2.1): the control loop ticks the subtree itself; this
leaf hands its call site's ports down through the `handoff` part and mirrors the control loop's answer.

Every tick it stages the bundle's id with the handed-down ports (the control loop ignores an id it already
holds, and owns the open attempt to its end); RUNNING until the up record answers for that id, then that answer every
tick: SUCCESS = the attempt is open, FAILURE = it is over (read {outcome}). No plan: FAILURE at once, nothing staged.
Its ports are the subtree's own, one for one; those marked `hands_down` go down with the request, the others are
the control loop's own values, which the planning period writes from the up record. It writes one key, after them:
`{handed_down}`, the primary it has handed down that the up record does not yet name (empty when none).

WHY (Zach, 2026-12-02, ruling R18: "a subtree as a leaf that executes on a faster ticking tree"; "it kind of looks
like one continuous behavior tree if you expand it all"): the call site in the tree file is unchanged; only its body
is swapped at load, on the planning thread.

WHY `{handed_down}` (ruling R24, dispatcher 2026-12-03, on Zach's R18 "N = 1 must reproduce the single-loop behaviour
exactly", 2026-12-02): until the control loop submits, `{executing}` does not name the primary, and the look-ahead
beside this call site would photograph a tray the arm is about to reach into. ViewClearsAt reads this key beside
`{executing}`; the key is thread planning's only, so `{executing}` keeps its one writer, thread control (P3).
"""

ID = "HandDownExecuteGraspMotion"
KIND = "action"
USES = ("handoff",)
PORTS = {
    "plan": {"type": "PlanBundle", "description": "the pick bundle to hand over and react on", "hands_down": True},
    "jtc": {"type": "JtcStatus", "description": "the controller's status as the loop published it before this tick"},
    "grasp_status": {"type": "GraspStatus", "description": "the grasp monitor's verdict of this period"},
    "state": {"type": "JointState", "description": "measured joints of this period"},
    "stopping": {"type": "bool", "description": "true: an empty hand goes to ready, never to a re-attempt", "hands_down": True},
    "decision_lead_ticks": {"type": "int", "description": "1 = decide on the tick whose controller step crosses the decision time", "hands_down": True},
    "executing": {"type": "Executing", "description": "the segments the controller names as active and pending"},
    "outcome": {"type": "PickOutcome", "description": "the latch: which bundle is open, which points are decided, how it ended"},
    "attempt": {"type": "PlanBundle", "description": "the bundle of the attempt now open: the plan, or the re-attempt a row switched to"},
    "submission": {"type": "Submission", "description": "the controller's answer to the last submit"},
    "handed_down": {"type": "string", "direction": "output", "default": "{handed_down}",
                    "description": "thread planning only: the primary handed down that the controller does not yet name; empty when none"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop.bt_handoff import hand_down_tick
    from robot_skills.pick_loop.bt_parts import take_parts

    (handoff,) = take_parts(params, USES)
    return hand_down_tick(params, "ExecuteGraspMotion", PORTS, handoff)


def halt(blackboard, params):
    from robot_skills.pick_loop.bt_handoff import hand_down_halt

    hand_down_halt(params)
