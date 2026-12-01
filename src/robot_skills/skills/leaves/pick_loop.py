"""Run the pick and place loop: the whole loop as one action, ticked RUNNING until it ends.

The first tick starts robot_skills' PickLoopSkill (the loop is attached to the robot's fast control loop, which ticks it
every control period); later ticks poll it: SUCCESS at a natural end (max_picks, the tray empty), FAILURE if the controller
aborted. A halt (a ReactiveSequence's StopRequested, a `now` swap) cancels it: no new pick or image, a held object is still
placed, and the arm ends at rest at ready on the loop's own clock after the halt returns. The driver supplies the skill:
``robot.pick_loop()`` -> a PickLoopSkill (pick_loop_agent's sim cell in v1). A dry run (no robot) marks it done after its
mock duration. WHY one leaf for the whole loop (Zach, 2026-12-01): "the pick loop is just running as a ticking ongoing
process, and the behavior tree can cancel that pick loop".
"""

ID = "PickLoop"
KIND = "action"
PORTS = {}
MOCK_DURATION_S = 60.0
OUTPUTS = ("pick_loop",)

# WHY module-level, keyed by the robot: a leaf module is stateless functions, but a stateful skill must outlive one tick; one
# pick loop per robot at a time (it drives that robot's one controller)
_ACTIVE: dict[int, object] = {}


def tick(blackboard, params):
    robot = params.get("robot")
    if robot is None:
        blackboard["pick_loop"] = "mock"
        return "SUCCESS"
    make = getattr(robot, "pick_loop", None)
    if not callable(make):
        blackboard["last_error"] = "PickLoop: the driver has no pick_loop()"
        return "FAILURE"
    skill = _ACTIVE.get(id(robot))
    if skill is None:
        skill = _ACTIVE[id(robot)] = make()
    result = skill.tick()
    if result != "RUNNING":
        _ACTIVE.pop(id(robot), None)
        blackboard["pick_loop"] = skill.why
        if result == "FAILURE":
            blackboard["last_error"] = f"PickLoop: {skill.why}"
    return result


def halt(blackboard, params):
    skill = _ACTIVE.pop(id(params.get("robot")), None)
    if skill is not None:
        skill.halt()  # cancel: the loop winds down to ready on its own clock
        blackboard["pick_loop"] = skill.why
