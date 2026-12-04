"""Watch the belt while it moves: look after look, SUCCESS on the first that found an item; RUNNING otherwise.

Beside MoveBelt in a Parallel it stops the leg the moment an item is seen (Zach, 2026-12-04: run the belt "slowly
until you maybe detect an item"). With `enabled` off (a look that takes a minute, the rig's) it never looks and
answers RUNNING, so the leg ends when the belt arrives and the search looks at the turnaround only. A failed look is
looked again; a halt cancels the look in flight.

WHY no `USES` (a SearchBelt leaf, not a pick leaf): a module-level USES makes a leaf part of the pick trees' census and
of the two-loop split's wiring check, which would make every pick cell bind a belt; here the parts are optional, taken
by name (`take_parts`) only when a cell turns the search on (GetGrasp's `belt_search_after_looks`).
"""

ID = "WatchForItems"
KIND = "action"
PORTS = {
    "enabled": {"type": "bool", "default": "true", "description": "false: no looks while the belt moves"},
    "seen": {"type": "ItemsInView", "direction": "output", "description": "the look that saw an item"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules
    from robot_skills.skills.leaves._forward_pass import poll

    enabled = params.get("enabled")
    if enabled not in (None, "") and not rules.truthy(enabled):  # unset is on
        return "RUNNING"
    outcome = poll(params, ("look", "events"), ID)
    if outcome is None or outcome.error or outcome.value is None or not outcome.value.found:
        return "RUNNING"
    return "SUCCESS", {"seen": outcome.value}


def halt(blackboard, params):
    from robot_skills.skills.leaves._forward_pass import cancel

    cancel(params, ("look", "events"), ID)
