"""Did the last look find an item? SUCCESS when `look` is there and found one; FAILURE otherwise (unset included)."""

ID = "ItemInView"
KIND = "condition"
PORTS = {"look": {"type": "ItemsInView", "description": "a look's answer"}}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    look = params.get("look")
    return "SUCCESS" if look is not None and getattr(look, "found", False) else "FAILURE"
