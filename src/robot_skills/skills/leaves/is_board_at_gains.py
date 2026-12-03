"""Does every board hold memory's gains? SUCCESS when each joint in scope runs memory's controller: its stored kp and kd times the
command path's gain scale within rel 1e-9 of memory's (effective) kp and kd, and the integral memory records.

A board that lost its gains (a reflash, a swap) while memory is still valid for the model is written back from memory, with no motion.
"""

ID = "IsBoardAtGains"
KIND = "condition"
PORTS = {
    "pid_targets_path": {"type": "", "default": "{pid_targets_path}", "description": "the targets file: which joints are in scope"},
    "pid_gains": {"type": "", "default": "{pid_gains}", "description": "memory: the gains the boards should hold"},
    "pid_joints": {"type": "", "default": "{pid_joints}", "description": "only these joints (unset: every joint of the targets the robot drives)"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.skills.tune_gains import steps

    return "SUCCESS" if steps.is_board_at_gains(params) else "FAILURE"
