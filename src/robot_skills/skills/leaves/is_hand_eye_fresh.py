"""Is the installed overhead camera pose recent, and did its own last check pass? HandEyeCalibration's first child:
SUCCESS here skips the whole calibration.

SUCCESS when `camera_pose` is younger than `max_age_s` and `check` is a passing check of THAT pose (its
`camera_pose_stamp` is the pose's stamp). A pose with no check, a failed check or a check of another pose fails, so a
pose nobody graded is calibrated again. Zach, 2026-12-02: "if the calibration is already recent and doesn't need to be
redone that's also fine". The rule is `skills.calibrate.hand_eye_report.hand_eye_is_fresh`.
"""

ID = "IsHandEyeFresh"
KIND = "condition"
PORTS = {
    "camera_pose": {"direction": "input", "type": "PoseStamped", "default": "{camera_pose}",
                    "description": "the installed camera pose, base from camera, stamped"},
    "check": {"direction": "input", "type": "HandEyeCheck", "default": "{camera_pose_check}",
              "description": "the last check of that pose: passed, camera_pose_stamp, stamp"},
    "max_age_s": {"direction": "input", "type": "double", "default": "86400",
                  "description": "younger than this, s (24 h)"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.skills.calibrate.hand_eye_report import DAY_S
    from robot_skills.skills.calibrate.validity import hand_eye_stale_reason

    # WHY the zero generation (PowerOn, 2026-12-03): a pose calibrated before the arm's zero moved is in the old frame;
    # one calibrated before a homing that repeated is not (skills/calibrate/validity.py). Absent: the age rule alone.
    why = hand_eye_stale_reason(params.get("camera_pose"), params.get("check"), now_s=float(params["now_s"]),
                                zero_generation=blackboard.get("zero_generation"),
                                max_age_s=float(params.get("max_age_s") or DAY_S))
    blackboard["hand_eye_why"] = why
    return "FAILURE" if why else "SUCCESS"
