"""Plan the belt search from where the belt stands now: the zigzag's turnarounds and an empty look on the ports.

The plan is skills/belt_search.py's pure `BeltSearch.plan(start, step, cap, speed)`: offsets +step, -step, +2 step,
-2 step, ... out to +/-cap from the start (Zach, 2026-12-04: "go backwards and forward in increasing amounts ... check
both sides"; the reading and its WHY are in that module). Unset settings take the defaults (100 mm, 500 mm, 20 mm/s).
`look` is cleared so a look from an earlier search is never read as this one's find. FAILURE on a setting that makes
no plan (a step of 0, a cap under one step), with nothing moved.

WHY no `USES` (a SearchBelt leaf, not a pick leaf): a module-level USES makes a leaf part of the pick trees' census and
of the two-loop split's wiring check, which would make every pick cell bind a belt; here the parts are optional, taken
by name (`take_parts`) only when a cell turns the search on (GetGrasp's `belt_search_after_looks`).
"""

ID = "PlanBeltSearch"
KIND = "action"
REACTIVE = True
PORTS = {
    "step_mm": {"type": "double", "default": "100", "description": "each turn reaches this much further out, mm"},
    "cap_mm": {"type": "double", "default": "500", "description": "never further than this from the start, mm"},
    "speed_mm_s": {"type": "double", "default": "20", "description": "the belt's speed on every leg, mm/s (slow)"},
    "search": {"type": "BeltSearch", "direction": "output", "description": "the search: its legs, where it stands"},
    "look": {"type": "ItemsInView", "direction": "output", "description": "cleared: no look of this search yet"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules
    from robot_skills.pick_loop.bt_parts import take_parts
    from robot_skills.skills.belt_search import CAP_MM, SPEED_MM_S, STEP_MM, BeltSearch

    (belt,) = take_parts(params, ("belt",))
    try:
        search = BeltSearch.plan(belt.position_mm(), rules.number(params.get("step_mm"), STEP_MM),
                                 rules.number(params.get("cap_mm"), CAP_MM),
                                 rules.number(params.get("speed_mm_s"), SPEED_MM_S))
    except ValueError:
        return "FAILURE", {"search": None, "look": None}
    return "SUCCESS", {"search": search, "look": None}
