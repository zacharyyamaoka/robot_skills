"""Is the unit calibrated for this description? Reads its CalibrationRecord through sim2real.unit_record.read_state:
another unit's record, a changed description or one older than the unit's `max_calibration_age` reads not calibrated.

With no robot (a mock run on robot_bt's simulated clock) it succeeds when the blackboard says so.
"""

ID = "IsUnitCalibrated"
KIND = "condition"
PORTS = {}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.tasks.commission import unit_state

    robot = params.get("robot")
    if robot is None:
        return "SUCCESS" if blackboard.get("calibrated") is True else "FAILURE"
    state = unit_state(robot.door)
    if state.calibrated:
        return "SUCCESS"
    robot.last_error = f"IsUnitCalibrated: no ({state.calibration.reason})"
    return "FAILURE"
