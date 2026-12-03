"""Plan a torque-constant calibration: which poses load which drive enough with a weighed mass in the claw (skills/system_id/kt_scale.py
`kt_plan`), in a fresh run folder under `calibration_dir` (`kt-<UTC stamp>/`, its plan.json beside the recordings to come).

A drive no pose loads past 1.5 x its friction prior is named in the plan, never fitted. FAILURE (with why) when no pose loads any drive
enough, when a pose is malformed, or when there is no cell (`robot`) to plan for. The first of CalibrateKt's Plan, Execute, Fit, Check,
Promote (Zach, Daily Note 2026-12-02: "In all of these routines you have like 3 steps usually: Plan, Execute data collection, fit").
"""

ID = "PlanKt"
KIND = "action"
PORTS = {
    "poses": {"type": "Poses", "description": "the training poses, one angle per joint (rad)"},
    "check_poses": {"type": "Poses", "description": "held-out poses the check scores the fitted scale on"},
    "friction_prior": {"type": "FrictionPrior", "description": "{joint: {coulomb_nm, ...}}: the friction the weight's torque must beat"},
    "calibration_dir": {"type": "string", "description": "the folder every calibration run is written under"},
    "planned_grams": {"type": "double", "default": "500", "description": "the weight the plan is sized for (grams)"},
    "plan": {"type": "KtPlan", "direction": "output", "description": "the plan (plain data, also plan.json)"},
    "run_dir": {"type": "string", "direction": "output", "description": "this run's folder"},
    "why": {"type": "string", "direction": "output", "description": "why it could not plan"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from pathlib import Path

    from robot_skills.skills.calibrate.run_folder import new_run_dir, write_json
    from robot_skills.skills.system_id.kt_scale import kt_plan

    robot = params.get("robot")
    if robot is None or getattr(robot, "robot_copy", None) is None:
        return "FAILURE", {"why": "plan: no cell to calibrate (robot.robot_copy)"}
    run_dir = new_run_dir(params.get("calibration_dir") or "~/.local/share/robot_skills/calibration", "kt")
    copy = robot.robot_copy
    prior = params.get("friction_prior") or {}
    friction = {joint: float(values.get("coulomb_nm", float("nan"))) for joint, values in dict(prior).items()}
    try:
        plan = kt_plan(copy.description, copy.config, params.get("poses") or (), params.get("check_poses") or (),
                       planned_mass_kg=float(params.get("planned_grams") or 500.0) / 1000.0, friction_nm=friction)
    except ValueError as error:
        return "FAILURE", {"run_dir": str(run_dir), "why": f"plan: {error}"}
    write_json(Path(run_dir) / "plan.json", plan)
    return "SUCCESS", {"plan": plan, "run_dir": str(run_dir)}
