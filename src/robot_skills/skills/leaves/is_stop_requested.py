"""Has a stop been asked for? Succeeds while the `stop` port is true.

A pure condition over its one port. The owner loop publishes the stop request on the blackboard before every tick,
latched (once true it stays true), from whatever its cell listens to: a stop file, a time limit, a refused write.
Under a ReactiveSequence (inverted) it is re-checked every tick, so a stop halts whatever runs behind it.

WHY a port and not the driver (Zach, 2026-12-02, pick stack redo, ruling R6: nothing reads from outside the
blackboard): a view can then draw where the stop comes from, and both tree controllers read the same entry.
`StopRequested` (tasks/leaves), which asks the robot driver, stays as it is for the trees that use it.
"""

ID = "IsStopRequested"
KIND = "condition"
USES = ()
PORTS = {
    "stop": {"type": "bool", "description": "the stop request the owner loop publishes before every tick (latched)"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules

    return "SUCCESS" if rules.truthy(params.get("stop")) else "FAILURE"
