"""Write gains to the boards and read them back: `source` tuned (the bench's result; a joint whose as-found board won is NOT written),
memory (memory's controller for this model), proposal (a deployed proposal; its canary is then pending) or backup (memory's
`pid_board_backup`, exactly: a failed canary's roll back).

Effective gains in, the board stores effective / the targets entry's `command_gain_scale`. A PD gain switches the board's integral off
(ilimit 0 where the board has one); a kept controller writes its integral as found. Never a motion command. A board that is not
simulated is refused before any configure unless `pid_allow_board_write` is true.
"""

ID = "WriteBoardGains"
KIND = "action"
PORTS = {
    "source": {"type": "string", "description": "tuned | memory | proposal | backup"},
    "pid_targets_path": {"type": "", "default": "{pid_targets_path}", "description": "the targets file: the model's digest and the joints in scope"},
    "pid_joints": {"type": "", "default": "{pid_joints}", "description": "only these joints (unset: every joint of the targets the robot drives)"},
    "pid_allow_board_write": {"type": "", "default": "{pid_allow_board_write}", "description": "a real board may be written (unset: false)"},
    "pid_tuned": {"type": "", "default": "{pid_tuned}", "description": "source tuned: the bench's result"},
    "pid_gains": {"type": "", "default": "{pid_gains}", "description": "source memory: memory's gains"},
    "pid_proposal": {"type": "", "default": "{pid_proposal}", "description": "source proposal: the deployed proposal per joint"},
    "pid_board_backup": {"type": "", "default": "{pid_board_backup}", "description": "source backup: the gains to put back"},
    "pid_canary": {"type": "", "direction": "inout", "default": "{pid_canary}", "description": "memory: set by a proposal, cleared by a roll back"},
    "pid_tuning_report": {"type": "", "direction": "inout", "default": "{pid_tuning_report}", "description": "this run's report"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    if params.get("robot") is None:
        return "FAILURE"
    from robot_skills.skills.tune_gains import steps

    return steps.write_board_gains(params)
