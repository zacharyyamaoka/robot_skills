"""Grade the fitted camera and write the run's HandEyeReport (CheckHandEye).

`skills.calibrate.hand_eye_report.check_hand_eye`, two checks because each sees what the other cannot:
(a) the reprojection map: per stop, its error with that stop left out of the fit, px and mm across the camera's line of
    sight at the marker (|px| x depth / f), blind along the line of sight (height);
(b) the belt: the touches the arm felt against the belt the camera sees through the candidate camera, point by point,
    and the deviation map over the box (`felt_vs_seen.compare_felt_seen`); the touches never enter the fit.
Gates (ports): stops seen, the 95th percentile left out one stop at a time, touches spread, every touch's felt minus
seen. It writes the report and succeeds whenever it could grade; PromoteHandEye installs only a passing one.
"""

ID = "CheckHandEye"
KIND = "action"
PORTS = {
    "fit": {"direction": "input", "type": "HandEyeFit", "default": "{hand_eye_fit}", "description": "FitHandEye's fit"},
    "plan": {"direction": "input", "type": "HandEyeStopPlan", "default": "{hand_eye_plan}",
             "description": "the stop plan (where each stop is, its facing angle, the points not reached)"},
    "touches": {"direction": "input", "type": "BeltTouches", "default": "{belt_touches}",
                "description": "the felt belt points"},
    "belt_look": {"direction": "input", "type": "BeltLook", "default": "{belt_look}",
                  "description": "the belt as the camera sees it, camera frame"},
    "min_stops_seen": {"direction": "input", "type": "int", "default": "12",
                       "description": "the camera must see the marker at this many stops"},
    "max_left_out_p95_mm": {"direction": "input", "type": "double", "default": "1.0",
                            "description": "95 % of stops, each left out, within this across the line of sight, mm"},
    "min_touches": {"direction": "input", "type": "int", "default": "3", "description": "belt touches, not in a line"},
    "belt_tolerance_mm": {"direction": "input", "type": "double", "default": "1.0",
                          "description": "every touch: felt minus seen within this, mm"},
    "report": {"direction": "output", "type": "HandEyeReport", "default": "",
               "description": "per stop and per touch rows, the belt map, every gate and its verdict"},
}
MOCK_DURATION_S = 1.0


def tick(blackboard, params):
    from robot_skills.skills.calibrate.hand_eye_fit import HandEyeFit
    from robot_skills.skills.calibrate.hand_eye_report import HandEyeGates, check_hand_eye
    from robot_skills.skills.calibrate.hand_eye_stops import HandEyeStopPlan

    robot = params.get("robot")
    if robot is None:
        return "SUCCESS", {"report": "mock"}
    if not isinstance(params.get("fit"), dict):
        blackboard["last_error"] = "CheckHandEye: no fit to grade"
        return "FAILURE"
    gates = HandEyeGates(min_stops_seen=int(params.get("min_stops_seen") or 12),
                         max_left_out_p95_mm=float(params.get("max_left_out_p95_mm") or 1.0),
                         min_touches=int(params.get("min_touches") or 3),
                         belt_tolerance_mm=float(params.get("belt_tolerance_mm") or 1.0))
    plan = params.get("plan")
    look = params.get("belt_look")
    clock = getattr(robot, "clock_s", None)
    report = check_hand_eye(HandEyeFit.from_dict(params["fit"]),
                            HandEyeStopPlan.from_dict(plan) if isinstance(plan, dict) else None,
                            params.get("touches"),
                            look.get("points_camera_m") if isinstance(look, dict) else None,
                            gates=gates, now_s=float(clock()) if callable(clock) else float(params["now_s"]))
    return "SUCCESS", {"report": report.to_dict()}
