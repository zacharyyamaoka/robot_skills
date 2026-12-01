"""Has the robot been power cycled since bring-up last finished?

Succeeds when `power_cycle_flag` is true. Whatever turns the robot on raises the flag; the bring-up tree lowers it once
it has redone what a power cycle undoes. Every other piece of state is kept across the cycle (full context: the robot
knows it was homed before), so the flag is what says "that may no longer hold".

With a robot attached (`params["robot"]`) that can tell (`robot.detect_power_cycle()`, e.g. its motor controllers
report they rebooted), a detected power cycle raises the flag here: the robot raises it, not a person.
"""

ID = "IsPowerCycleFlagSet"
KIND = "condition"
PORTS = {}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    robot = params.get("robot")
    if robot is not None and hasattr(robot, "detect_power_cycle") and robot.detect_power_cycle():
        blackboard["power_cycle_flag"] = True
    return "SUCCESS" if blackboard.get("power_cycle_flag") is True else "FAILURE"
