"""Count a closed pick into the history, once.

Nothing changes for no outcome, one still pending, or one already counted (by bundle id), so it is safe after every
pick and again in the wind-down. A pick that was refused, cancelled or lost adds no attempt. `picks_done` is the
successes so far (what `max_picks` counts). Always SUCCESS.

WHY the counts are on ports (Zach, 2026-12-02: all data moves through ports): what the trees decide on (picks left,
the rank's memory of misses) is `history`, never the ledger, so a tree runs the same with any recorder.
"""

ID = "Tally"
KIND = "action"
REACTIVE = True
USES = ()
PORTS = {
    "outcome": {"type": "PickOutcome",
                "description": "the latch: which bundle is open, which points are decided, how it ended"},
    "history": {"type": "PickHistory", "direction": "inout", "description": "the counts the trees decide on"},
    "picks_done": {"type": "int", "direction": "output", "description": "successes so far"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules

    history, picks_done = rules.tally(params.get("outcome"), params.get("history"))
    return "SUCCESS", {"history": history, "picks_done": int(picks_done)}
