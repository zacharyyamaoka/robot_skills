"""Look at the belt once, with it standing still: SUCCESS when the look found an item (any graspable target in view
and in reach, by the cell's own rule), FAILURE when it found none or the look failed. The answer goes to `look`
either way (None when the look itself failed).

The look is the cell's stock look behind its `look` part (robot_bt's call shape: submit, poll, cancel), so it may take
milliseconds in a twin or a minute on the rig; the leaf polls it, and a halt cancels it.

WHY no `USES` (a SearchBelt leaf, not a pick leaf): a module-level USES makes a leaf part of the pick trees' census and
of the two-loop split's wiring check, which would make every pick cell bind a belt; here the parts are optional, taken
by name (`take_parts`) only when a cell turns the search on (GetGrasp's `belt_search_after_looks`).
"""

ID = "LookForItems"
KIND = "action"
PORTS = {
    "look": {"type": "ItemsInView", "direction": "output", "description": "what the look saw"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.skills.leaves._forward_pass import poll

    outcome = poll(params, ("look", "events"), ID)
    if outcome is None:
        return "RUNNING"
    seen = None if outcome.error else outcome.value
    return ("SUCCESS" if seen is not None and seen.found else "FAILURE"), {"look": seen}


def halt(blackboard, params):
    from robot_skills.skills.leaves._forward_pass import cancel

    cancel(params, ("look", "events"), ID)
