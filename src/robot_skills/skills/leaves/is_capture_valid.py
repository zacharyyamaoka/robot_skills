"""Does this calibration capture still hold? A background map, a ChArUco sweep or a touch set that is there AND still valid.

SUCCESS when the capture on `capture` holds against the robot's current context (`robot.calibration_context()`: `now_utc`,
the full-arm `homed` stamp, the camera's `hand_eye` stamp): taken on the homing / camera pose that is still current and at
most its `max_age_s` ago (skills/calibrate/calibration_capture.py has the rule and its WHY). FAILURE with the reason on
`why` otherwise, and for nothing captured.

WHY "valid, not present" (Zach 2026-12-02, the conveyor calibration subtree: "check whether the background image has been
captured ... whether the conveyor surface has been felt"; the real gate pick_fast/lib/belt_homed_stale.py): a touch set
from before a re-homing, or a background from before the camera moved, says nothing about now. Without a robot (a mock
run) only presence is judged.
"""

ID = "IsCaptureValid"
KIND = "condition"
USES = ()
PORTS = {
    "capture": {"type": "CalibrationCapture", "description": "the capture to judge (None: never captured)"},
    "why": {"type": "string", "direction": "output", "description": "empty when it holds, else why not"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.skills.calibrate.calibration_capture import capture_stale_reason

    capture = params.get("capture")
    robot = params.get("robot")
    if robot is None:
        why = "" if capture is not None else "never captured"
    else:
        context = dict(robot.calibration_context())
        why = capture_stale_reason(capture, context["now_utc"], context)
    return ("SUCCESS" if not why else "FAILURE"), {"why": why}
