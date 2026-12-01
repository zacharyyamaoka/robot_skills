"""Calibrate the camera to the robot (intrinsics and hand-eye, whatever the driver's calibration covers).

With a driver (`robot.calibrate_camera() -> calibration id | True`), its result becomes `camera_calibration`; a
string (e.g. a CameraPose stamp or file) is kept as is, so the saved state says which calibration the run used. On a
real arm, wire `calibrate_camera()` to robot_skills' hand-eye skill (the RefreshHandEyePose leaf's skill). A dry run
(no robot) marks it done.
"""

ID = "CalibrateCamera"
KIND = "action"
PORTS = {}
MOCK_DURATION_S = 60.0


def tick(blackboard, params):
    robot = params.get("robot")
    if robot is None:
        blackboard["camera_calibration"] = "mock"
        return "SUCCESS"
    if blackboard.get("homed") is not True:
        blackboard["last_error"] = "CalibrateCamera: the arm is not homed"
        return "FAILURE"
    result = robot.calibrate_camera()
    if not result:
        blackboard["last_error"] = "CalibrateCamera: the driver's camera calibration failed"
        return "FAILURE"
    blackboard["camera_calibration"] = result if isinstance(result, str) else True
    return "SUCCESS"
