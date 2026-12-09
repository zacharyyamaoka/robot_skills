"""Propose better gains from the motion the robot already made (`pid_deployment_logs`): per joint, pidtuna fine_tune against the gains
the board runs, on a twin of the GIVEN model (`tune_gains.deployed.propose`, looked up when this ticks). Moves nothing; writes the
proposal, whether it changes anything (`changes`), and the drift it read (reported, never written to the model).
"""

ID = "ProposeFromLogs"
KIND = "action"
PORTS = {
    "pid_targets_path": {"type": "", "default": "{pid_targets_path}", "description": "the targets file: the calibrated model (read-only)"},
    "pid_deployment_logs": {"type": "", "default": "{pid_deployment_logs}", "description": "the logs folder (tune_gains.deployed.save_logs)"},
    "pid_objective": {"type": "", "default": "{pid_objective}", "description": "pidtuna Objective fields (unset: Objective())"},
    "pid_joints": {"type": "", "default": "{pid_joints}", "description": "only these joints (unset: every joint of the targets the robot drives)"},
    "pid_proposal": {"type": "", "direction": "output", "default": "{=}", "description": "{joint: proposal} until it is applied"},
    "changes": {"type": "bool", "direction": "output", "description": "true when the proposal changes a joint's gains"},
    "pid_tuning_report": {"type": "", "direction": "inout", "default": "{pid_tuning_report}", "description": "this run's report"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    if params.get("robot") is None:
        return "FAILURE"
    from robot_skills.skills.tune_gains import steps

    return steps.propose_from_logs(params)
