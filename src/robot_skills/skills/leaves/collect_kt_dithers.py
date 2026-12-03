"""Execute a torque-constant plan's paired dithers once (skills/system_id/kt_scale.py `kt_sequence`, played by the cell's `robot.run`):
bare with `grams` 0, or with the weighed mass the operator clamped. Every recording is saved in the run folder (`runs/*.npz`).

The feed-forward carries the description's gravity plus the stated mass at the tool, so the loaded run holds the same poses as the bare
one. FAILURE (with why) when the run did not finish or the mass is not a number.
"""

ID = "CollectKtDithers"
KIND = "action"
PORTS = {
    "plan": {"type": "KtPlan", "description": "PlanKt's plan"},
    "grams": {"type": "string", "default": "0", "description": "the weighed mass in the claw (grams); 0 for the bare run"},
    "run_dir": {"type": "string", "description": "this run's folder"},
    "runs": {"type": "SequenceRuns", "direction": "output", "description": "the recorded run (robot_msgs SequenceRun), one"},
    "why": {"type": "string", "direction": "output", "description": "why there is no recording"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.skills.calibrate.run_folder import save_runs
    from robot_skills.skills.system_id.kt_scale import kt_sequence

    robot, plan = params.get("robot"), params.get("plan")
    if robot is None or getattr(robot, "run", None) is None or plan is None:
        return "FAILURE", {"why": "execute: no cell to run on, or no plan"}
    try:
        grams = float(params.get("grams") or 0.0)
    except ValueError:
        return "FAILURE", {"why": f"execute: the mass {params.get('grams')!r} is not grams"}
    copy = robot.robot_copy
    run = robot.run(kt_sequence(copy.description, copy.config, plan, payload_kg=grams / 1000.0))
    if params.get("run_dir"):
        save_runs(params["run_dir"], [run], prefix=f"kt-{grams:g}g-")
    if run.status != "done":
        return "FAILURE", {"why": f"execute: the {grams:g} g dithers ended {run.status}"}
    return "SUCCESS", {"runs": (run,)}
