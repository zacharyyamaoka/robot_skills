"""Check a torque-constant fit before it is proposed: on the held-out poses the rise the fitted scale predicts must match the measured one
(within 5 %, each pose's cycles averaged), and every scale must be plausible (0.7-1.3). skills/system_id/kt_scale.py `check_kt`; written
to the run folder as check.json.

FAILURE (with why: every failing drive) when the check is red: a sign flip of the board's torque, a wrong mass, a scale the arm cannot
have.
"""

ID = "CheckKt"
KIND = "action"
PORTS = {
    "plan": {"type": "KtPlan", "description": "PlanKt's plan"},
    "fit": {"type": "KtFit", "description": "FitKt's fit"},
    "baseline": {"type": "SequenceRuns", "description": "the bare dithers"},
    "loaded": {"type": "SequenceRuns", "description": "the dithers with the weight clamped"},
    "run_dir": {"type": "string", "description": "this run's folder"},
    "check": {"type": "Check", "direction": "output", "description": "passed, per drive held-out errors, failures"},
    "why": {"type": "string", "direction": "output", "description": "the failures, when red"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from pathlib import Path

    from robot_skills.skills.calibrate.run_folder import write_json
    from robot_skills.skills.system_id.kt_scale import check_kt

    robot, plan, fit = params.get("robot"), params.get("plan"), params.get("fit")
    if robot is None or plan is None or fit is None:
        return "FAILURE", {"why": "check: no cell, plan or fit"}
    check = check_kt(robot.robot_copy.description, fit, tuple(params.get("baseline") or ()), tuple(params.get("loaded") or ()),
                     plan=plan, mass_kg=float(fit["mass_kg"]))
    if params.get("run_dir"):
        write_json(Path(params["run_dir"]) / "check.json", check)
    if not check["passed"]:
        return "FAILURE", {"check": check, "why": "check: " + "; ".join(check["failures"])}
    return "SUCCESS", {"check": check}
