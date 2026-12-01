"""Run hand-eye calibration and publish only a fresh pose with a passing held-out score."""

ID = "RefreshHandEyePose"
KIND = "action"
PORTS = {}
MOCK_DURATION_S = 0.0
INPUTS = ("camera", "camera_pose")
OUTPUTS = ("camera_pose",)

_MAX_AGE_S = 24 * 60 * 60


def _fresh(pose, now_s):
    return pose is not None and 0.0 <= now_s - pose.header.stamp <= _MAX_AGE_S


def tick(blackboard, params):
    from robot_bt.skill_leaf import skill_leaf
    from robot_models.results import CameraPose
    from robot_msgs.geometry import PoseStamped
    from robot_skills.skills.calibrate import hand_eye

    prior = blackboard.get("camera_pose")
    prior_pose = PoseStamped.from_dict(prior) if prior is not None else None
    now_s = params["now_s"]
    robot = params.get("robot")
    # WHY stage privately: skill_leaf writes its identified fields even on failure,
    # so the current pose must never be its output key until promotion passes.
    staged = {"camera": blackboard.get("camera")}
    clock = getattr(robot, "clock_s", None)
    try:
        if robot is None or not staged["camera"]:
            return "FAILURE"
        refresh = skill_leaf(hand_eye.hand_eye_sequence, hand_eye.identify_hand_eye, writes={"candidate": None})
        status = refresh.tick(staged, params)
    finally:
        if callable(clock):
            now_s = max(now_s, clock())
        if prior is not None and not _fresh(prior_pose, now_s):
            blackboard.pop("camera_pose")

    if status == "SUCCESS":
        candidate = CameraPose.from_dict(staged["candidate"])
        score = candidate.held_out_rms_px
        if score is not None and 0.0 <= score <= hand_eye.MAX_HELD_OUT_RMS_PX and _fresh(candidate.pose, now_s):
            blackboard["camera_pose"] = candidate.pose.to_dict()
            return "SUCCESS"

    return "FAILURE"
