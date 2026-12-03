"""Execute a friction plan: one sequence per drive (its speed-ladder sweeps at two poses, the other joints held, then its two-sided
breakaway ramps; skills/system_id/friction_id.py `friction_sequences`), each played by the cell's `robot.run` and saved in the run folder
(`runs/*.npz`, board temperature included: a covariate for later, never fitted on here).

FAILURE (with why) when a sequence did not finish.
"""

ID = "CollectFrictionRuns"
KIND = "action"
PORTS = {
    "plan": {"type": "FrictionPlan", "description": "PlanFriction's plan"},
    "run_dir": {"type": "string", "description": "this run's folder"},
    "runs": {"type": "SequenceRuns", "direction": "output", "description": "the recorded runs (robot_msgs SequenceRun), one per drive"},
    "why": {"type": "string", "direction": "output", "description": "which run did not finish"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.skills.calibrate.run_folder import save_runs
    from robot_skills.skills.system_id.friction_id import friction_sequences

    robot, plan = params.get("robot"), params.get("plan")
    if robot is None or getattr(robot, "run", None) is None or plan is None:
        return "FAILURE", {"why": "execute: no cell to run on, or no plan"}
    copy = robot.robot_copy
    runs = []
    for sequence in friction_sequences(copy.description, copy.config, plan):
        run = robot.run(sequence)
        runs.append(run)
        if params.get("run_dir"):
            save_runs(params["run_dir"], [run], prefix=f"{len(runs) - 1:02d}-")
        if run.status != "done":
            return "FAILURE", {"runs": tuple(runs), "why": f"execute: {sequence.name} ended {run.status}"}
    return "SUCCESS", {"runs": tuple(runs)}
