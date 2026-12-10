"""Does the board answer? One read: this joint, with a finite position, speed and torque. Reads only, never
commands, so a warm restart that runs it still sends zero motion commands. A silent bus fails here, before anything moves.

With no robot (a mock run on robot_bt's simulated clock) it succeeds.
"""

ID = "CheckComms"
KIND = "condition"
PORTS = {}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.tasks.commission import check_comms

    robot = params.get("robot")
    if robot is None:
        return "SUCCESS"
    try:
        ok, reason = check_comms(robot.door)
    except Exception as error:  # noqa: BLE001  (a check that cannot run is a failed check, named)
        ok, reason = False, f"{ID}: could not run ({type(error).__name__}: {error})"
    if not ok:
        robot.last_error = reason
    return "SUCCESS" if ok else "FAILURE"
