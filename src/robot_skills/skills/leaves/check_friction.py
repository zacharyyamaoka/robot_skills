"""Check a friction fit before it is proposed: on each drive's held-out-speed sweep, the fitted feed-forward against today's constants by
sim2real's feedback share (RMS(effort - feedforward) / RMS(effort) on moving rows): the fitted one must be lower, every drive's held-out
error small and every value physical (skills/system_id/friction_id.py `check_friction`). Written to the run folder as check.json.

FAILURE (with why: every failure) when red.
"""

ID = "CheckFriction"
KIND = "action"
PORTS = {
    "plan": {"type": "FrictionPlan", "description": "PlanFriction's plan"},
    "runs": {"type": "SequenceRuns", "description": "CollectFrictionRuns' recordings"},
    "fit": {"type": "FrictionFit", "description": "FitFriction's fit"},
    "prior": {"type": "FrictionPrior", "description": "today's constants, the bar the fit must beat"},
    "run_dir": {"type": "string", "description": "this run's folder"},
    "check": {"type": "Check", "direction": "output", "description": "passed, feedback_share {fitted, today}, per drive, failures"},
    "why": {"type": "string", "direction": "output", "description": "the failures, when red"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from pathlib import Path

    from robot_skills.skills.calibrate.run_folder import write_json
    from robot_skills.skills.system_id.friction_id import check_friction

    robot, plan, fit = params.get("robot"), params.get("plan"), params.get("fit")
    if robot is None or plan is None or fit is None:
        return "FAILURE", {"why": "check: no cell, plan or fit"}
    check = check_friction(robot.robot_copy.description, fit, tuple(params.get("runs") or ()), plan=plan, prior=params.get("prior") or {})
    if params.get("run_dir"):
        write_json(Path(params["run_dir"]) / "check.json", check)
    if not check["passed"]:
        return "FAILURE", {"check": check, "why": "check: " + "; ".join(check["failures"])}
    return "SUCCESS", {"check": check}
