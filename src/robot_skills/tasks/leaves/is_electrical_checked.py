"""Has the electrical warm-up passed since the last power cycle or reassembly?

Succeeds when `electrical_checked` is true: the speed ramp ran to full speed with the power bus healthy at every rung.
A power cycle clears it (PreflightCheck), and so does a person flagging that the robot was rebuilt
(`python3 -m robot_behaviour_tree.preflight reassembled <name>`), because a new cable or connector is what trips first.
"""

ID = "IsElectricalChecked"
KIND = "condition"
PORTS = {}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    return "SUCCESS" if blackboard.get("electrical_checked") is True else "FAILURE"
