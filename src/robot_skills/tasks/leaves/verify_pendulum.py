"""Hold and track with PD + gravity feed-forward from the records (skills/calibrate/pendulum_verify.py), judged from
the encoder: holds within 0.1 deg at rest, moves within 0.25 deg of the plan. Values IdentifyPendulum just found are
checked and then written as the CalibrationRecord; a failed check leaves the old record (or none) in place.

With no robot (a mock run on robot_bt's simulated clock) it succeeds.
"""

ID = "VerifyPendulum"
KIND = "action"
PORTS = {}
MOCK_DURATION_S = 10.0


def tick(blackboard, params):
    from robot_skills.tasks.commission import verify_unit

    robot = params.get("robot")
    if robot is None:
        return "SUCCESS"
    robot.actions.append(ID)
    try:
        ok, reason = verify_unit(robot.door, robot.identified)
    except Exception as error:  # noqa: BLE001  (a step that raises failed, named; the tree says not ready)
        ok, reason = False, f"{ID}: raised {type(error).__name__}: {error}"
    said = getattr(robot, "said", None)
    if said is not None:
        said.append(reason)
    if not ok:
        robot.last_error = reason
    return "SUCCESS" if ok else "FAILURE"
