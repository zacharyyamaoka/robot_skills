"""Is the unit homed on THIS boot? Reads its HomedRecord through sim2real.unit_record.read_state (this unit, this
description, this boot id): a board that lost power has a new boot id, and its zero is gone.

With no robot (a mock run on robot_bt's simulated clock) it succeeds when the blackboard says so.
"""

ID = "IsUnitHomed"
KIND = "condition"
PORTS = {}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.tasks.commission import unit_state

    robot = params.get("robot")
    if robot is None:
        return "SUCCESS" if blackboard.get("homed") is True else "FAILURE"
    state = unit_state(robot.door)
    if state.homed:
        return "SUCCESS"
    robot.last_error = f"IsUnitHomed: no ({state.homing.reason})"
    return "FAILURE"
