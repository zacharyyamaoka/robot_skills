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
    "max_age_s": {"direction": "input", "type": "double", "default": "2592000",
                  "description": "younger than this, s (30 days; Zach 2026-12-04: age is yellow, not a reason to "
                                 "refit daily)"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.skills.calibrate.hand_eye_report import DAY_S, hand_eye_is_fresh

    max_age_s = float(params.get("max_age_s") or DAY_S)
    fresh = hand_eye_is_fresh(params.get("camera_pose"), params.get("check"), now_s=float(params["now_s"]),
                              max_age_s=max_age_s)
    return "SUCCESS" if fresh else "FAILURE"
