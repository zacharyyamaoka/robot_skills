"""Are the gains tuned for THIS model? SUCCESS when memory's `pid_gains` holds every joint in scope with the targets file's digest.

A new calibration is a new targets file, so its digest differs and the bench tunes again; the same model never moves the robot twice.
"""

ID = "IsGainsTuned"
KIND = "condition"
PORTS = {
    "pid_targets_path": {"type": "", "default": "{pid_targets_path}", "description": "the targets file: the calibrated model (read-only)"},
    "pid_gains": {"type": "", "default": "{pid_gains}", "description": "memory: {joint: {kp, kd, ki, ilimit, tier, model_digest, ...}}"},
    "pid_joints": {"type": "", "default": "{pid_joints}", "description": "only these joints (unset: every joint of the targets the robot drives)"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.skills.tune_gains import steps

    return "SUCCESS" if steps.is_gains_tuned(params) else "FAILURE"
