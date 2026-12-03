"""Judge the live proposal on the logs made since it went in: pidtuna's canary rule (keep when the live cost is at least halfway to the
prediction). Writes `keep`; FAILURE only when there is nothing to judge it on. The tree records a kept proposal and rolls back the rest.
"""

ID = "JudgeCanary"
KIND = "action"
PORTS = {
    "pid_targets_path": {"type": "", "default": "{pid_targets_path}", "description": "the targets file: the calibrated model (read-only)"},
    "pid_deployment_logs": {"type": "", "default": "{pid_deployment_logs}", "description": "the logs since the proposal went in"},
    "pid_objective": {"type": "", "default": "{pid_objective}", "description": "pidtuna Objective fields (unset: Objective())"},
    "pid_canary": {"type": "", "direction": "inout", "default": "{pid_canary}", "description": "memory: the live proposal; its verdict is added"},
    "keep": {"type": "bool", "direction": "output", "description": "true when every joint's live logs confirm the proposal"},
    "pid_tuning_report": {"type": "", "direction": "inout", "default": "{pid_tuning_report}", "description": "this run's report"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.skills.tune_gains import steps

    return steps.judge_canary(params)
