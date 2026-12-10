"""Fit the overhead camera (and marker #20's mount) on ALL the stops; grade each stop by leaving it out (FitHandEye).

`skills.calibrate.hand_eye_fit.fit_hand_eye`: the camera's six numbers and the mount's six, on the four corners at
every stop where the camera saw the marker, starting from the installed pose (else the description's prior). Then one
refit per stop with that stop left out, predicting it: the grade, never the installed pose. WHY fit on all (Zach,
2026-12-02): "I prefer to overfit to reality and just make sure we have examples that cover the distribution";
refits cost compute, not arm time. Writes the fit as JSON (HandEyeFit.to_dict, one row per stop). It succeeds whenever
it produced a fit, converged or not: the gates in CheckHandEye judge it, so a bad run still gets its report.
"""

ID = "FitHandEye"
KIND = "action"
PORTS = {
    "views": {"direction": "input", "type": "HandEyeViews", "default": "{hand_eye_views}",
              "description": "CollectHandEye's views"},
    "camera_pose": {"direction": "input", "type": "PoseStamped", "default": "{camera_pose}",
                    "description": "the installed camera pose, if any: the fit starts there"},
    "marker_id": {"direction": "input", "type": "int", "default": "20", "description": "the hand marker's id"},
    "fit": {"direction": "output", "type": "HandEyeFit", "default": "",
            "description": "the camera fitted on all stops (less the few the grade flags) and one row per stop (fit and left-out residual, px and mm)"},
}
MOCK_DURATION_S = 5.0
MIN_SEEN_STOPS = 3      # hand_eye_fit.fit_hand_eye fits nothing on fewer


def tick(blackboard, params):
    from robot_skills.skills.calibrate.hand_eye_fit import HandEyeView, fit_hand_eye
    from robot_skills.skills.calibrate.hand_eye_stops import camera_prior_of, mount_of

    robot = params.get("robot")
    if robot is None:
        return "SUCCESS", {"fit": "mock"}
    views = params.get("views")
    if not isinstance(views, list) or not views:
        blackboard["last_error"] = "FitHandEye: no views collected"
        return "FAILURE"
    # WHY a named refusal (homing-fixes round 3, 2026-12-10): a capture the camera could not read now costs one stop, not the
    # whole stop run; when that leaves fewer stops than the fit needs, say so instead of handing on an unconverged fit
    seen = sum(1 for view in views if isinstance(view, dict) and view.get("corners_px") is not None)
    if seen < MIN_SEEN_STOPS:
        blackboard["last_error"] = (f"FitHandEye: the marker was seen at {seen} of {len(views)} stops "
                                    f"(the fit needs {MIN_SEEN_STOPS})")
        return "FAILURE"
    rd = robot.robot_copy.description
    fit = fit_hand_eye([HandEyeView.from_dict(view) for view in views], intrinsics=rd.intrinsics,
                       mount=mount_of(rd, int(params.get("marker_id") or 20)),
                       camera_prior=camera_prior_of(rd, params.get("camera_pose")),
                       base_frame=getattr(rd, "base_frame", "base_link"))
    return "SUCCESS", {"fit": fit.to_dict()}
