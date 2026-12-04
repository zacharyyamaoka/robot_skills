"""Install the fitted camera pose only when every gate passed; hand the report to the driver either way.

The driver saves the run (`robot.save_hand_eye(report)`: the deployment writes report.json and run.rrd where it keeps
them; robot_skills never imports a viewer). On a pass: `camera_pose` becomes the candidate (stamped with its newest
capture) and `check` records that this pose passed, which is what IsHandEyeFresh reads next time. On a failed gate the
installed pose and its check stay as they were, the reasons go to `last_error`, and it fails: a candidate that fails
a gate is never installed (the RefreshHandEyePose rule).
"""

ID = "PromoteHandEye"
KIND = "action"
PORTS = {
    "report": {"direction": "input", "type": "HandEyeReport", "default": "{hand_eye_report}",
               "description": "CheckHandEye's report"},
    "camera_pose": {"direction": "output", "type": "PoseStamped", "default": "",
                    "description": "the installed camera pose, written only on a pass"},
    "check": {"direction": "output", "type": "HandEyeCheck", "default": "",
              "description": "{passed, camera_pose_stamp, stamp, gates} of the installed pose, written only on a pass"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    robot = params.get("robot")
    report = params.get("report")
    if robot is None:
        return "SUCCESS"
    if not isinstance(report, dict):
        blackboard["last_error"] = "PromoteHandEye: no report"
        return "FAILURE"
    save = getattr(robot, "save_hand_eye", None)
    if callable(save):
        save(report)
    if not report.get("passed"):
        blackboard["last_error"] = "PromoteHandEye: not installed: " + "; ".join(report.get("reasons") or ["no verdict"])
        return "FAILURE"
    pose = report["camera_pose"]
    check = {"passed": True, "camera_pose_stamp": float(pose["header"]["stamp"]), "stamp": float(report["stamp"]),
             "gates": report.get("gates", {}),
             # WHY: the pose holds only on the arm's zero generation it was calibrated on (skills/calibrate/validity.py)
             "zero_generation": blackboard.get("zero_generation")}
    return "SUCCESS", {"camera_pose": pose, "check": check}
