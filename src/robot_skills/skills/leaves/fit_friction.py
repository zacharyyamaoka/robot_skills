"""Fit each swept drive's friction on the board's torque (the units a feed-forward command carries): Fc0, the load term Kl and net viscous
(sim2real.fit.load_friction, BAM's M3 Fc = Fc0 + Kl |tau|), the plain odd-in-v fit beside it (Kl = 0, sim2real.fit.feedforward), and the
static level from the two-sided breakaway (sim2real.fit.breakaway), all through skills/system_id/friction_id.py `identify_friction`.
Written to the run folder as fit.json.

FAILURE (with why, the fit still written) when a planned drive could not be fitted.
"""

ID = "FitFriction"
KIND = "action"
PORTS = {
    "plan": {"type": "FrictionPlan", "description": "PlanFriction's plan"},
    "runs": {"type": "SequenceRuns", "description": "CollectFrictionRuns' recordings"},
    "run_dir": {"type": "string", "description": "this run's folder"},
    "fit": {"type": "FrictionFit", "direction": "output", "description": "per drive coulomb_nm, load_coeff, static_nm, viscous ..."},
    "why": {"type": "string", "direction": "output", "description": "which drive could not be fitted, and why"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from pathlib import Path

    from robot_skills.skills.calibrate.run_folder import write_json
    from robot_skills.skills.system_id.friction_id import identify_friction

    robot, plan = params.get("robot"), params.get("plan")
    if robot is None or plan is None or not params.get("runs"):
        return "FAILURE", {"why": "fit: no cell, plan or recordings"}
    fit = identify_friction(robot.robot_copy.description, tuple(params["runs"]), plan=plan)
    if params.get("run_dir"):
        write_json(Path(params["run_dir"]) / "fit.json", fit)
    if fit["failures"] or not fit["drives"]:
        return "FAILURE", {"fit": fit, "why": "fit: " + ("; ".join(fit["failures"]) or "no drive fitted")}
    return "SUCCESS", {"fit": fit}
