"""Plan a friction calibration with no hands: per drive, the two candidate poses that load it most differently (the load term Kl
separates from Fc0 only across loads), a speed ladder each way plus one held-out speed, and a two-sided breakaway ramp
(skills/system_id/friction_id.py `friction_plan`), in a fresh run folder under `calibration_dir` (`friction-<UTC stamp>/`, plan.json).

`drives`: the joint names to sweep, comma-separated. FAILURE (with why) when no drive can be swept or there is no cell.
"""

ID = "PlanFriction"
KIND = "action"
PORTS = {
    "poses": {"type": "Poses", "description": "candidate sweep poses, one angle per joint (rad)"},
    "drives": {"type": "string", "description": "the drives to sweep, comma-separated joint names"},
    "prior": {"type": "FrictionPrior", "description": "{joint: {coulomb_nm, viscous_nm_s_rad}}: today's constants (sizes the ramp)"},
    "calibration_dir": {"type": "string", "description": "the folder every calibration run is written under"},
    "plan": {"type": "FrictionPlan", "direction": "output", "description": "the plan (plain data, also plan.json)"},
    "run_dir": {"type": "string", "direction": "output", "description": "this run's folder"},
    "why": {"type": "string", "direction": "output", "description": "why it could not plan"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from pathlib import Path

    from robot_skills.skills.calibrate.run_folder import new_run_dir, write_json
    from robot_skills.skills.system_id.friction_id import friction_plan

    robot = params.get("robot")
    if robot is None or getattr(robot, "robot_copy", None) is None:
        return "FAILURE", {"why": "plan: no cell to calibrate (robot.robot_copy)"}
    run_dir = new_run_dir(params.get("calibration_dir") or "~/.local/share/robot_skills/calibration", "friction")
    drives = tuple(name.strip() for name in str(params.get("drives") or "").split(",") if name.strip())
    copy = robot.robot_copy
    try:
        plan = friction_plan(copy.description, copy.config, params.get("poses") or (), drives=drives, prior=params.get("prior") or {},
                             period_s=float(getattr(robot, "period_s", 0.02)))
    except ValueError as error:
        return "FAILURE", {"run_dir": str(run_dir), "why": f"plan: {error}"}
    write_json(Path(run_dir) / "plan.json", plan)
    return "SUCCESS", {"plan": plan, "run_dir": str(run_dir)}
