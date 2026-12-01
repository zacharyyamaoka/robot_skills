"""Does this script use a capability? Succeeds when `capability` is in the blackboard's `uses` list.

The script declares what it will use (`preflight(ARM, name, uses=("camera",))`), and the pre-flight check runs only
the checks those capabilities need (Zach, Dec 1 2026: "You can submit what type of capabilities you will test on the
robot and that will determine like what type of preflight checks need to run. If you are not gonna use the camera then
we don't need to do those things!").
"""

ID = "Uses"
KIND = "condition"
PORTS = {
    "capability": {"type": "std::string", "description": "A capability the script declared, e.g. camera"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    return "SUCCESS" if params["capability"] in (blackboard.get("uses") or ()) else "FAILURE"
