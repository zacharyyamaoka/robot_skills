"""Forget the camera calibration, so the next script that uses the camera recalibrates (IsCameraCalibrated fails).

Used when a homing moved (HomingRepeated failed): the arm's frame may have shifted under the hand-eye. The same effect
as `python3 -m robot_skills.tasks.preflight camera-moved <name>`, decided by the tree instead of by hand; the reason is
kept as `camera_calibration_cleared` so the trace says why the camera recalibrated.
"""

ID = "ClearCameraCalibration"
KIND = "action"
PORTS = {}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    blackboard["camera_calibration"] = None
    blackboard["camera_calibration_cleared"] = "homing moved: " + str(blackboard.get("homing_repeat", "fail"))
    return "SUCCESS"
