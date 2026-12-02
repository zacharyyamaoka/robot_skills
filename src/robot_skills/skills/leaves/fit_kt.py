"""Fit each drive's torque-constant scale (true torque / the board's) from the bare and loaded dithers: friction-cancelled loaded minus
bare board torque against the weighed mass x the description's per-kg gravity column at the tool (skills/system_id/kt_scale.py
`identify_kt`; the regression and its 95 % interval are sim2real.fit.known_mass's). Written to the run folder as fit.json.

FAILURE (with why, the fit still written) when no drive is identified.
"""

ID = "FitKt"
KIND = "action"
PORTS = {
    "plan": {"type": "KtPlan", "description": "PlanKt's plan"},
    "baseline": {"type": "SequenceRuns", "description": "the bare dithers"},
    "loaded": {"type": "SequenceRuns", "description": "the dithers with the weight clamped"},
    "grams": {"type": "string", "description": "the weighed mass (grams), as the operator typed it"},
    "run_dir": {"type": "string", "description": "this run's folder"},
    "fit": {"type": "KtFit", "direction": "output", "description": "per drive kt_scale, ci95, rows, why"},
    "why": {"type": "string", "direction": "output", "description": "why nothing was identified"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from pathlib import Path

    from robot_skills.skills.calibrate.run_folder import write_json
    from robot_skills.skills.system_id.kt_scale import identify_kt

    robot, plan = params.get("robot"), params.get("plan")
    if robot is None or plan is None or not params.get("baseline") or not params.get("loaded"):
        return "FAILURE", {"why": "fit: no cell, plan or recordings"}
    try:
        mass_kg = float(params.get("grams")) / 1000.0
    except (TypeError, ValueError):
        return "FAILURE", {"why": f"fit: the mass {params.get('grams')!r} is not grams"}
    fit = identify_kt(robot.robot_copy.description, tuple(params["baseline"]), tuple(params["loaded"]), plan=plan, mass_kg=mass_kg)
    if params.get("run_dir"):
        write_json(Path(params["run_dir"]) / "fit.json", fit)
    if not fit["identified"]:
        reasons = "; ".join(f"{joint}: {drive['why']}" for joint, drive in fit["drives"].items() if drive["why"])
        return "FAILURE", {"fit": fit, "why": f"fit: no drive identified ({reasons})"}
    return "SUCCESS", {"fit": fit}
