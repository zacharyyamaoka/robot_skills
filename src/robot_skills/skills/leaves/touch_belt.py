"""Feel the belt: four guarded touch-offs at the corners of the hand-eye workspace box, pulled in (TouchBelt).

The touches are `skills.calibrate.hand_eye_stops.belt_touch_points(rd.hand_eye_workspace)`, each a straight-down
`touch_off.Touch`, as a `TouchOffSpec` the driver runs (`robot.touch_off(spec)` -> [{name, xyz_base_m, stamp}], the
contact of each touch in the base frame). The deployment's own touch-off settings (its safety trip levels) come from
`rd.belt_touch_spec(touches)` when the description has one; otherwise the spec carries no trip levels and the driver
supplies its own. Four, not three: three fix a plane with nothing left over to check it. Writes `touches` as
{points, stamp}; the belt check compares them with what the camera sees, and they never enter the camera fit.
"""

ID = "TouchBelt"
KIND = "action"
PORTS = {
    "touches": {"direction": "output", "type": "BeltTouches", "default": "",
                "description": "the felt belt points {points: [{name, xyz_base_m, stamp}], stamp}"},
}
MOCK_DURATION_S = 120.0


def tick(blackboard, params):
    from robot_skills.skills.calibrate.hand_eye_stops import belt_touch_points
    from robot_skills.skills.calibrate.touch_off import SafetyTrip, TouchOffSpec

    robot = params.get("robot")
    if robot is None:
        return "SUCCESS", {"touches": "mock"}
    touch_off = getattr(robot, "touch_off", None)
    if not callable(touch_off):
        blackboard["last_error"] = "TouchBelt: the driver has no touch_off(spec)"
        return "FAILURE"
    rd = robot.robot_copy.description
    touches = belt_touch_points(rd.hand_eye_workspace)
    make_spec = getattr(rd, "belt_touch_spec", None)
    spec = make_spec(touches) if callable(make_spec) else TouchOffSpec(
        touches=touches, stop_residual_nm={}, safety=SafetyTrip(load_nm={}, short_nm={}), samples=3,
        name="hand-eye belt touches")
    felt = [dict(point) for point in touch_off(spec) or ()]
    if len(felt) < 3:
        blackboard["last_error"] = f"TouchBelt: {len(felt)} of {len(touches)} touches found the belt"
        return "FAILURE"
    clock = getattr(robot, "clock_s", None)
    stamp = float(clock()) if callable(clock) else float(params["now_s"])
    return "SUCCESS", {"touches": {"points": felt, "stamp": stamp}}
