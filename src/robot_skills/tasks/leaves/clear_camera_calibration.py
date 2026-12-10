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
    from robot_skills.skills.leaves.home import homing_time_s
    from robot_skills.tasks.power_on import next_zero_generation

    blackboard["camera_calibration"] = None
    # the zero moved: a new zero generation starts now, so what was measured through the encoders on the old one (the
    # hand-eye, the belt touches, the conveyor's touch set) is redone (tasks/power_on.py: the same rule, one place)
    clock = getattr(params.get("robot"), "clock_s", None)
    blackboard["zero_generation"] = next_zero_generation(blackboard.get("zero_generation"), "fail")
    blackboard["homed_at_s"] = homing_time_s(clock, params.get("now_s"))
    blackboard["camera_calibration_cleared"] = "homing moved: " + str(blackboard.get("homing_repeat", "fail"))
    return "SUCCESS"
