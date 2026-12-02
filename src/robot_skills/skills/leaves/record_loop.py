"""Record the loop's own state with the run's records (the `events` part): `stop` (why it is stopping) and
`finished` (it holds at rest).

The reason is what the loop was told (`reason`, a stop request), else "object_in_hand" (a held object with no
place), else which natural end the counts reached (`max_picks`, `tray_empty`). Always SUCCESS.
"""

ID = "RecordLoop"
KIND = "action"
REACTIVE = True
USES = ("events",)
PORTS = {
    "state": {"type": "string", "description": "stop or finished"},
    "reason": {"type": "string", "description": "why the loop was asked to stop; empty for a natural end"},
    "picks_done": {"type": "int", "description": "successes so far"},
    "empty_looks": {"type": "int", "description": "looks in a row that found no grasp"},
    "outcome": {"type": "PickOutcome",
                "description": "the latch: which bundle is open, which points are decided, how it ended"},
    "max_picks": {"type": "int", "description": "0 or less = no limit"},
    "empty_looks_to_stop": {"type": "int", "description": "0 or less = no limit"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules
    from robot_skills.pick_loop.bt_parts import take_parts

    (events,) = take_parts(params, USES)
    outcome = params.get("outcome")
    reason = rules.stop_reason_of(params.get("reason"), params.get("picks_done"), params.get("empty_looks"), outcome,
                                  max_picks=params.get("max_picks"),
                                  empty_looks_to_stop=params.get("empty_looks_to_stop"))
    events.loop(str(params.get("state")), {"reason": reason, "picks_done": params.get("picks_done"),
                                           "empty_looks": params.get("empty_looks"), "outcome": outcome},
                float(params["now_s"]))
    return "SUCCESS"
