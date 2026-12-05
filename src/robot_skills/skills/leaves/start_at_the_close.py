"""Where the next pick starts when its plan begins at the claw's close: the state the controller will command at the
hand-over on the open attempt's place, before the place runs.

The time is the "handover" rule's (`StartOnTheMove`): the end of the release, or the plan lead from now if later, on
the place's own clock. It is answered while the primary still lifts: once its bottom decision is taken with the
attempt open and before its top is decided. FAILURE otherwise, and when that time is at or past the place's end.
The start is owned by the place, so the controller checks it at the hand-over like any timed start; a miss at the
top makes it stale (`StartGone` drops the plan).

WHY (the overlap-lift switch, default off; pick20 five-bar sim, 2026-12-04: ~15 attempts/min, capped by a next plan
begun only at the lift's top): the planning loop gets its request at the close, so planning overlaps the lift.
"""

ID = "StartAtTheClose"
KIND = "action"
REACTIVE = True
USES = ()
PORTS = {
    "jtc": {"type": "JtcStatus", "description": "the controller's status as the loop published it before this tick"},
    "executing": {"type": "Executing", "description": "the segments the controller names as active and pending"},
    "plan_timing": {"type": "PlanTiming", "description": "recent plan latencies: the lead"},
    "attempt": {"type": "PlanBundle", "description": "the bundle of the attempt now open"},
    "outcome": {"type": "PickOutcome", "description": "the latch: which points of the open attempt are decided"},
    "lead_margin_s": {"type": "double", "default": "0.05", "description": "added to the slowest recent plan"},
    "at": {"type": "string", "default": "handover", "description": "handover (as StartOnTheMove's) or release_or_rest (no plan on the move unless it is ready at the lift's top)"},
    "start": {"type": "StartState", "direction": "output", "description": "the state at the hand-over on the place"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules

    start = rules.start_at_the_close(params.get("jtc"), params.get("executing"), params.get("plan_timing"),
                                     params.get("attempt"), params.get("outcome"),
                                     lead_margin_s=params.get("lead_margin_s"), at=params.get("at") or "handover")
    if start is None:
        return "FAILURE"
    return "SUCCESS", {"start": start}
