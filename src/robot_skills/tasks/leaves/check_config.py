"""Does the hardware match the description of record? robot_diagnostics' stock agreement check (mode "mismatches",
none allowed) over the joint names, the reply's joint, the control period and the description's gravity entry. Reads only.

With no robot (a mock run on robot_bt's simulated clock) it succeeds.
"""

ID = "CheckConfig"
KIND = "condition"
PORTS = {}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.tasks.commission import check_config

    robot = params.get("robot")
    if robot is None:
        return "SUCCESS"
    try:
        ok, reason = check_config(robot.door)
    except Exception as error:  # noqa: BLE001  (a check that cannot run is a failed check, named)
        ok, reason = False, f"{ID}: could not run ({type(error).__name__}: {error})"
    if not ok:
        robot.last_error = reason
    return "SUCCESS" if ok else "FAILURE"
