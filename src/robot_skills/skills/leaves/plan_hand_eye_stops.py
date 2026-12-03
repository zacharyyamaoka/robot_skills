"""Plan the hand-eye stops: face-on stops over the workspace box, marker #20 turned straight at the camera.

`skills.calibrate.hand_eye_stops.plan_hand_eye_stops` on what the description gives: the arm as functions
(`rd.hand_eye_arm()`: FK of the marker's link, the claw's floor points, joint limits, seeds), the marker's mount
(`rd.fiducials`, id `marker_id`), the camera (`rd.intrinsics`; its pose is the installed `camera_pose` when there is one,
else `rd.camera_prior`, CAD is enough to face it), the box (`rd.hand_eye_workspace`: x/y ranges, heights over the belt,
grid step, random stops, the claw's 15 mm floor) and where the arm parks (`rd.hand_eye_park`). A grid over the box at
every height, then random fill; the grid points the arm cannot reach face-on stay in the plan as `unreached`, each with
the straightest facing found there. Writes the plan as JSON (HandEyeStopPlan.to_dict).
"""

ID = "PlanHandEyeStops"
KIND = "action"
PORTS = {
    "camera_pose": {"direction": "input", "type": "PoseStamped", "default": "{camera_pose}",
                    "description": "the installed camera pose, if any: the stops face it (else the description's prior)"},
    "marker_id": {"direction": "input", "type": "int", "default": "20", "description": "the hand marker's id"},
    "plan": {"direction": "output", "type": "HandEyeStopPlan", "default": "",
             "description": "the stops in flying order, the points not reached, the box"},
}
MOCK_DURATION_S = 2.0


def tick(blackboard, params):
    from robot_skills.skills.calibrate.hand_eye_stops import camera_prior_of, mount_of, plan_hand_eye_stops

    robot = params.get("robot")
    if robot is None:
        return "SUCCESS", {"plan": "mock"}
    rd = robot.robot_copy.description
    park = getattr(rd, "hand_eye_park", None)
    plan = plan_hand_eye_stops(rd.hand_eye_arm(), mount_of(rd, int(params.get("marker_id") or 20)),
                               camera_prior_of(rd, params.get("camera_pose")), rd.hand_eye_workspace,
                               intrinsics=rd.intrinsics, park=None if park is None else park.positions,
                               marker_id=int(params.get("marker_id") or 20))
    if not plan.stops:
        blackboard["last_error"] = "PlanHandEyeStops: no stop the arm can reach face-on"
        return "FAILURE", {"plan": plan.to_dict()}
    return "SUCCESS", {"plan": plan.to_dict()}
