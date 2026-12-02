"""Did the joints follow the last motion freely?

Compares the peak joint tracking error of the last motion (`peak_tracking_error_deg`) with the allowed error
(`max_tracking_error_deg`). A joint that is caught (a snagged wire, an unexpected obstacle in space that should be
free) lags its command, so this fails. With no robot (the mock has no joints to measure) an unknown number succeeds;
with a robot attached it fails: an unmeasured number is never a pass.
"""

ID = "CheckTrackingError"
KIND = "condition"
PORTS = {
    "peak_tracking_error_deg": {
        "direction": "input",
        "type": "double",
        "default": "{peak_tracking_error_deg}",
        "description": "Largest joint tracking error during the last motion, degrees",
    },
    "max_tracking_error_deg": {
        "direction": "input",
        "type": "double",
        "default": "{max_tracking_error_deg}",
        "description": "Largest tracking error that still counts as moving freely, degrees",
    },
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    peak = params.get("peak_tracking_error_deg")
    limit = params.get("max_tracking_error_deg")
    if peak is None or limit is None:
        # WHY fail closed on a robot (2026-12-02, the rack's real acceptance driver; Zach: "a gate's first test is every
        # input missing must not pass"): an unmeasured number on a robot is never a pass; the mock has nothing to measure
        return "FAILURE" if params.get("robot") is not None else "SUCCESS"
    return "SUCCESS" if float(peak) <= float(limit) else "FAILURE"
