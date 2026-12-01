"""Lower the Power Cycle Flag.

Run once everything a power cycle undid has been redone, so the flag means "bring-up has not caught up with the last
power cycle yet".

With a robot attached that latches its power-cycle report (`robot.acknowledge_power_cycle()`), the report is cleared
too, so the next `IsPowerCycleFlagSet` only sees a new power cycle.
"""

ID = "ClearPowerCycleFlag"
KIND = "action"
PORTS = {}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    robot = params.get("robot")
    if robot is not None and hasattr(robot, "acknowledge_power_cycle"):
        robot.acknowledge_power_cycle()
    blackboard["power_cycle_flag"] = False
    return "SUCCESS"
