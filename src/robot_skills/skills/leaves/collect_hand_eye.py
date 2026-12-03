"""Fly the hand-eye stops and capture each one: move, settle, take a picture; then park and look at the empty belt.

A skill leaf (robot_bt.skill_leaf) over `skills.calibrate.hand_eye_stops.hand_eye_stop_sequence` (the plan as one
robot_msgs HwCommandSequence: per stop a settled move then a capture tagged with the stop's name, hand_eye_sequence's
step pair) and `hand_eye_fit.views_from_recording` (per stop the measured joints, base-from-tool on the model at them,
and marker #20's corners when the camera saw it). The driver runs the sequence (`robot.run`). Writes `views` (one per
stop, seen or not) and `belt_look` (the parked camera's belt points, camera frame, thinned to `max_belt_points`).
"""

ID = "CollectHandEye"
KIND = "action"
PORTS = {
    "plan": {"direction": "input", "type": "HandEyeStopPlan", "default": "{hand_eye_plan}",
             "description": "PlanHandEyeStops' plan"},
    "camera": {"direction": "input", "type": "string", "default": "overhead",
               "description": "the camera's device address in the driver"},
    "marker_id": {"direction": "input", "type": "int", "default": "20", "description": "the hand marker's id"},
    "max_belt_points": {"direction": "input", "type": "int", "default": "20000",
                        "description": "thin the belt look to at most this many points"},
    "views": {"direction": "output", "type": "HandEyeViews", "default": "",
              "description": "per stop: measured joints, tool pose on the model, the marker's corners (or none)"},
    "belt_look": {"direction": "output", "type": "BeltLook", "default": "",
                  "description": "the empty belt as the camera sees it: {points_camera_m, stamp}"},
}
MOCK_DURATION_S = 150.0


def tick(blackboard, params):
    from robot_bt.skill_leaf import skill_leaf
    from robot_skills.skills.calibrate.hand_eye_fit import thin_points, views_from_recording
    from robot_skills.skills.calibrate.hand_eye_stops import HandEyeStopPlan, hand_eye_stop_sequence

    robot = params.get("robot")
    if robot is None:
        return "SUCCESS", {"views": "mock", "belt_look": "mock"}
    if not isinstance(params.get("plan"), dict):
        blackboard["last_error"] = "CollectHandEye: no stop plan"
        return "FAILURE"
    marker_id = int(params.get("marker_id") or 20)
    limit = int(params.get("max_belt_points") or 20000)

    def stops(rd, config, plan, *, camera="overhead"):
        return hand_eye_stop_sequence(rd, HandEyeStopPlan.from_dict(plan), camera,
                                      park=getattr(rd, "hand_eye_park", None))

    def identify(rd, recording):
        views, belt = views_from_recording(rd, recording, marker_id=marker_id)
        stamp = max((capture.stamp for capture in recording.captures.values()), default=None)
        look = None if belt is None else {"points_camera_m": thin_points(belt, limit).tolist(),
                                          "stamp": None if stamp is None else float(stamp)}
        return {"views": [view.to_dict() for view in views], "belt_look": look}

    collect = skill_leaf(stops, identify, writes={"result": None})
    staged = {"plan": params["plan"]}
    status = collect.tick(staged, {"camera": params.get("camera") or "overhead", "robot": robot,
                                   "now_s": params.get("now_s")})
    result = staged.get("result") or {}
    if status != "SUCCESS":
        blackboard["last_error"] = "CollectHandEye: the stop run did not complete"
        return "FAILURE"
    return "SUCCESS", {"views": result.get("views"), "belt_look": result.get("belt_look")}
