"""Is this run the given stage? SUCCESS when the run's `stage` (bench | deployed) is the one this branch is for.

TuneGains picks its subtree with it: bench tunes on trajectories the robot plays, deployed improves the gains from the robot's own logs.
"""

ID = "StageIs"
KIND = "condition"
PORTS = {
    "stage": {"type": "string", "description": "the stage this branch runs: bench | deployed"},
    "current": {"type": "string", "default": "{stage}", "description": "the run's stage (the blackboard's stage)"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    wanted, current = str(params.get("stage") or "").strip(), str(params.get("current") or "").strip()
    return "SUCCESS" if wanted and current == wanted else "FAILURE"
