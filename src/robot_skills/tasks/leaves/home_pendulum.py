"""Home the pendulum at its bottom (HomePendulumBottom, no define) and write a HomedRecord for this boot, the zero
generation one up from the last record's.

With no robot (a mock run on robot_bt's simulated clock) it succeeds.
"""

ID = "HomePendulum"
KIND = "action"
PORTS = {}
MOCK_DURATION_S = 80.0


def tick(blackboard, params):
    from robot_skills.tasks.commission import home_unit

    robot = params.get("robot")
    if robot is None:
        return "SUCCESS"
    robot.actions.append(ID)
    try:
        ok, reason = home_unit(robot.door)
    except Exception as error:  # noqa: BLE001  (a step that raises failed, named; the tree says not ready)
        ok, reason = False, f"{ID}: raised {type(error).__name__}: {error}"
    said = getattr(robot, "said", None)
    if said is not None:
        said.append(reason)
    if not ok:
        robot.last_error = reason
    return "SUCCESS" if ok else "FAILURE"
