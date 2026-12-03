"""Read the boards' gains now into memory's `pid_board_backup` ({joint: {kp, kd}}), right before a write: what a restore puts back.
"""

ID = "BackupBoardGains"
KIND = "action"
PORTS = {
    "pid_targets_path": {"type": "", "default": "{pid_targets_path}", "description": "the targets file: which joints are in scope"},
    "pid_joints": {"type": "", "default": "{pid_joints}", "description": "only these joints (unset: every joint of the targets the robot drives)"},
    "pid_board_backup": {"type": "", "direction": "inout", "default": "{pid_board_backup}", "description": "memory: the boards' gains before the latest write"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    if params.get("robot") is None:
        return "FAILURE"
    from robot_skills.skills.tune_gains import steps

    return steps.backup_board_gains(params)
