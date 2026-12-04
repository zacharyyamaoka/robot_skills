"""End a belt search that found nothing: always FAILURE, with why on `why` ("belt searched +/-500 mm, nothing in view",
or where and why the belt stopped it), and where the belt was left."""

ID = "GiveUpBeltSearch"
KIND = "action"
REACTIVE = True
PORTS = {
    "search": {"type": "BeltSearch", "description": "the search"},
    "why": {"type": "string", "direction": "output", "description": "why the search found nothing"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    search = params.get("search")
    if search is None:
        return "FAILURE", {"why": "no belt search was planned"}
    return "FAILURE", {"why": f"{search.why_nothing()}; belt left {search.offset_text()}"}
