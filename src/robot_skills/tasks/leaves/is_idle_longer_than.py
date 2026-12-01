"""Has the robot been inactive for longer than a threshold?

Compares the clock with `last_active_s` (when the robot was last active). Succeeds when the gap is longer than
`threshold_s`, or when the robot has no record of ever being active. A long rest means the motors may have cooled,
been swapped, or the scene may have changed, so a warm-up no longer holds.
"""

ID = "IsIdleLongerThan"
KIND = "condition"
PORTS = {
    "threshold_s": {
        "direction": "input",
        "type": "double",
        "default": "3600",
        "description": "Idle time, in seconds, after which the robot counts as cold",
    },
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    last_active_s = blackboard.get("last_active_s")
    if last_active_s is None:
        return "SUCCESS"
    threshold_s = float(params.get("threshold_s") or PORTS["threshold_s"]["default"])
    return "SUCCESS" if params["now_s"] - float(last_active_s) > threshold_s else "FAILURE"
