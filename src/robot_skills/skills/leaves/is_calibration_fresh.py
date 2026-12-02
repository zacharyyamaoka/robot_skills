"""Fresh? A routine's current result (`result`: what PromoteCalibration made current, {"path", "status", "created_unix_s"}) is younger
than `max_age_h` and its file still exists: SUCCESS, and the routine has nothing to do (its outcome says so). No result (the wizard seeds
"" for none), an old one or a missing file: FAILURE, so the routine plans, executes, fits, checks and promotes.
"""

ID = "IsCalibrationFresh"
KIND = "condition"
PORTS = {
    "result": {"type": "", "description": "the routine's current result, or empty for none"},
    "max_age_h": {"type": "double", "default": "24", "description": "a result older than this is stale"},
    "outcome": {"type": "string", "direction": "output", "description": "fresh: when it was made, and where (on SUCCESS)"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    import time
    from collections.abc import Mapping
    from pathlib import Path

    result = params.get("result")
    if not isinstance(result, Mapping) or not result.get("path") or not Path(str(result["path"])).is_file():
        return "FAILURE"
    age_h = (time.time() - float(result.get("created_unix_s") or 0.0)) / 3600.0
    if age_h >= float(params.get("max_age_h") or 24.0):
        return "FAILURE"
    return "SUCCESS", {"outcome": f"passed; fresh: {result.get('status', '')} {age_h:.1f} h ago ({result['path']})"}
