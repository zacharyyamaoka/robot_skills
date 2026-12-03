"""Close a calibration that stopped short: write its run folder's report (`report.json`) with the outcome, "skipped: <why>" when nothing
was measured wrong (no answer in 5 min, payload_unknown) or "failed: <why>" (skills/calibrate/run_folder.py `step_outcome`), with
whatever it got to (plan, fit, check), and hand the outcome on. No proposed result is written. Always SUCCESS: the routine's tree wraps
it in a ForceFailure, so the routine still fails and CalibrateAll records the step and runs the next.

A run that stopped before its folder existed gets one here, so every routine leaves a report.
"""

ID = "ReportCalibration"
KIND = "action"
PORTS = {
    "routine": {"type": "string", "description": "kt or friction"},
    "calibration_dir": {"type": "string", "description": "the folder every calibration run is written under"},
    "run_dir": {"type": "string", "description": "this run's folder, if it got that far"},
    "why": {"type": "string", "description": "why it stopped"},
    "plan": {"type": "", "description": "the routine's plan, if any"},
    "fit": {"type": "", "description": "the routine's fit, if any"},
    "check": {"type": "Check", "description": "the routine's check, if any"},
    "outcome": {"type": "string", "direction": "output", "description": "skipped: why / failed: why"},
    "report_dir": {"type": "string", "direction": "output", "description": "the folder the report is in"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.skills.calibrate.run_folder import new_run_dir, report, step_outcome

    routine = str(params.get("routine") or "calibration")
    run_dir = params.get("run_dir") or new_run_dir(params.get("calibration_dir") or "~/.local/share/robot_skills/calibration", routine)
    outcome = step_outcome(params.get("why"))
    report(run_dir, routine, outcome, why=str(params.get("why") or ""), plan=params.get("plan"), fit=params.get("fit"),
           check=params.get("check"))
    return "SUCCESS", {"outcome": outcome, "report_dir": str(run_dir)}
