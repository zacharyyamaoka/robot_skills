"""Is the belt search over? SUCCESS when every leg has been begun or the belt refused one; FAILURE while legs remain.
An unset search is over (there is nothing to search with)."""

ID = "BeltSearchOver"
KIND = "condition"
PORTS = {"search": {"type": "BeltSearch", "description": "the search"}}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    search = params.get("search")
    return "SUCCESS" if search is None or search.over else "FAILURE"
