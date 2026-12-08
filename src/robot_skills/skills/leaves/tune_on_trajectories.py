"""Tune kp and kd at the bench, on trajectories the robot plays: per joint, the analytic seed of the GIVEN model, then pidtuna's tune
with the model's feed-forward on (these gains deploy), and, when `pid_compare_feedforward`, with it off, plus FF only, all scored on the
same held-out tapes. Writes `pid_tuned` and the report; never the board, memory or the model.

Refused before anything moves: a real board without `pid_allow_board_write` (its result could not be written), and FF only on a real
board (`pid_ff_only` true).
"""

ID = "TuneOnTrajectories"
KIND = "action"
PORTS = {
    "pid_targets_path": {"type": "", "default": "{pid_targets_path}", "description": "the targets file: the calibrated model (read-only)"},
    "pid_tuning_ledger": {"type": "", "default": "{pid_tuning_ledger}", "description": "the ledger; the tuning logs are kept beside it"},
    "pid_objective": {"type": "", "default": "{pid_objective}", "description": "pidtuna Objective fields (unset: Objective())"},
    "pid_compare_feedforward": {"type": "", "default": "{pid_compare_feedforward}", "description": "also tune FB only and compare (unset: true)"},
    "pid_ff_only": {"type": "", "default": "{pid_ff_only}", "description": "score FF only: unset = on a simulated backend, true = insist, false = skip"},
    "pid_allow_board_write": {"type": "", "default": "{pid_allow_board_write}", "description": "a real board may be written (unset: false)"},
    "pid_joints": {"type": "", "default": "{pid_joints}", "description": "only these joints (unset: every joint of the targets the robot drives)"},
    "pid_tuned": {"type": "", "direction": "output", "default": "{=}", "description": "{joint: {kp, kd, ki, ilimit, data_source, document}} until recorded"},
    "pid_tuning_report": {"type": "", "direction": "inout", "default": "{pid_tuning_report}", "description": "this run's report"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    if params.get("robot") is None:
        return "FAILURE"  # WHY: there is nothing to tune on without a robot
    from robot_skills.skills.tune_gains import steps

    return steps.tune_on_trajectories(params)
