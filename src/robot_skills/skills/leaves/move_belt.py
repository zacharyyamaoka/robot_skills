"""Move the belt to `target_mm` from the search's start in ONE continuous move at the search's slow speed; RUNNING
while it moves, SUCCESS on arrival, FAILURE when the belt refuses or loses the move. A halt stops the belt where it is.

The move is computed from the belt's own reading (target minus where it is), so a leg cut short by a halt is made up
by the next one, and a target past the search's cap is refused before anything moves: the belt never goes further
than +/-cap from the start. Each start and end reading is counted on the search (travel, furthest offset).

WHY one move per leg (memory belt-sign-and-items-in-view: belt-net steps of 5 mm or less move about half what was
commanded): a leg is 100-1000 mm, one command. WHY the halt stops it: the search's watch saw an item, and Zach wants
the belt stopped "until you maybe detect an item" (2026-12-04).

WHY no `USES` (a SearchBelt leaf, not a pick leaf): a module-level USES makes a leaf part of the pick trees' census and
of the two-loop split's wiring check, which would make every pick cell bind a belt; here the parts are optional, taken
by name (`take_parts`) only when a cell turns the search on (GetGrasp's `belt_search_after_looks`).
"""

ID = "MoveBelt"
KIND = "action"
PORTS = {
    "search": {"type": "BeltSearch", "direction": "inout", "description": "the search: start, cap, speed; readings counted"},
    "target_mm": {"type": "double", "description": "where to, mm from the search's start"},
    "speed_mm_s": {"type": "double", "description": "unset: the search's own speed"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from dataclasses import replace

    from robot_skills.pick_loop import bt_functions as rules
    from robot_skills.pick_loop.bt_parts import take_parts
    from robot_skills.skills.belt_search import ARRIVED_MM

    (belt,) = take_parts(params, ("belt",))
    search = params.get("search")
    if search is None or params.get("target_mm") in (None, ""):
        return "FAILURE"
    memory = params["memory"]
    if "started" not in memory:
        target = float(params["target_mm"])
        search = search.read(belt.position_mm())
        if not search.within_cap(target):
            refused = f"target {target:+.0f} mm is past the search's cap of +/-{search.cap_mm:g} mm"
            return "FAILURE", {"search": replace(search, refused=refused)}
        delta = search.start_mm + target - search.position_mm
        if abs(delta) < ARRIVED_MM:
            return "SUCCESS", {"search": search}
        belt.start(delta, rules.number(params.get("speed_mm_s"), search.speed_mm_s))
        memory["started"] = True
        return "RUNNING", {"search": search}
    status = str(belt.status())
    if status == "moving":
        return "RUNNING"
    memory.clear()
    search = search.read(belt.position_mm())
    if status == "done":
        return "SUCCESS", {"search": search}
    return "FAILURE", {"search": replace(search, refused=status or "the belt answered nothing")}


def halt(blackboard, params):
    """Stop the belt where it is: the move is no longer wanted."""
    memory = params.get("memory") or {}
    if memory.pop("started", None):
        wiring = params.get("robot")
        belt = getattr(wiring, "belt", None)
        if belt is not None:
            belt.stop()
