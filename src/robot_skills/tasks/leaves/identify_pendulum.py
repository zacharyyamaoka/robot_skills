"""Identify the pendulum's gravity moment and its Coulomb and viscous friction from constant-speed sweeps through the
bottom (skills/calibrate/pendulum.py, fitted with sim2real.fit.feedforward). Needs a fresh homed record. Writes nothing:
VerifyPendulum records the values once they pass in use.

With no robot (a mock run on robot_bt's simulated clock) it succeeds.
"""

ID = "IdentifyPendulum"
KIND = "action"
PORTS = {}
MOCK_DURATION_S = 15.0


def tick(blackboard, params):
    from robot_skills.tasks.commission import identify_values

    robot = params.get("robot")
    if robot is None:
        return "SUCCESS"
    robot.actions.append(ID)
    try:
        ok, reason, robot.identified = identify_values(robot.door)
    except Exception as error:  # noqa: BLE001  (a step that raises failed, named; the tree says not ready)
        ok, reason = False, f"{ID}: raised {type(error).__name__}: {error}"
    said = getattr(robot, "said", None)
    if said is not None:
        said.append(reason)
    if not ok:
        robot.last_error = reason
    return "SUCCESS" if ok else "FAILURE"
