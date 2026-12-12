"""Is the camera calibrated? Succeeds when `camera_calibration` is set.

A calibration stays good until someone says the camera may have moved: a flagged reassembly
(`python3 -m robot_behaviour_tree.preflight reassembled <name>`) or `... camera-moved <name>` clears it. WHY not on a power cycle:
cutting power does not move a camera; repairs and re-attaching do (Zach, Dec 1 2026: "Let's say you do repairs you
reattach").
"""

ID = "IsCameraCalibrated"
KIND = "condition"
PORTS = {}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    return "SUCCESS" if blackboard.get("camera_calibration") else "FAILURE"
