"""Begin the belt search's next leg: its turnaround becomes the target. FAILURE when every leg has been begun (or the
belt refused one), so the tree stops moving the belt.

The legs are the pure plan's (skills/belt_search.py): offsets +100, -100, +200, -200, ... from the start.
"""

ID = "NextBeltLeg"
KIND = "action"
REACTIVE = True
PORTS = {
    "search": {"type": "BeltSearch", "direction": "inout", "description": "the search; its next leg is begun"},
    "target_mm": {"type": "double", "direction": "output", "description": "this leg's turnaround, mm from the start"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    search = params.get("search")
    nxt = None if search is None else search.advanced()
    if nxt is None:
        return "FAILURE"
    return "SUCCESS", {"search": nxt, "target_mm": nxt.target_mm}
