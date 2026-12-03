"""Say how a wizard step that has no outcome of its own ended (IdentifyMasses): `passed` "true" gives "passed"; otherwise "skipped: why"
when nothing was measured wrong (payload_unknown, no answer in time) or "failed: why" (skills/calibrate/run_folder.py `step_outcome`).
With no `why`, the step's own `result` says it (a MassParameters dict: its detail and the masses still missing).
"""

ID = "StepOutcome"
KIND = "action"
PORTS = {
    "passed": {"type": "bool", "default": "false", "description": "true: the step succeeded"},
    "why": {"type": "string", "description": "why it did not (empty: it said nothing)"},
    "result": {"type": "", "description": "the step's result, read for a reason when `why` is empty (detail, missing)"},
    "outcome": {"type": "string", "direction": "output", "description": "passed / skipped: why / failed: why"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from collections.abc import Mapping

    from robot_skills.skills.calibrate.run_folder import step_outcome

    if str(params.get("passed")).strip().lower() == "true":
        return "SUCCESS", {"outcome": "passed"}
    why = str(params.get("why") or "").strip()
    result = params.get("result")
    if not why and isinstance(result, Mapping) and result.get("detail"):
        missing = ", ".join(map(str, result.get("missing") or ()))
        why = str(result["detail"]) + (f" (missing {missing})" if missing else "")
    return "SUCCESS", {"outcome": step_outcome(why)}
