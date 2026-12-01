"""Capture the empty-belt background map: the CaptureBackground stateful skill as a tree leaf.

The first tick sends start to world_model's background builder, later ticks poll it (RUNNING while it integrates the camera
stream, SUCCESS when it saved a map, FAILURE when it refused), and a halt sends cancel. The driver supplies the request client:
``robot.background_requests()`` -> start / status / cancel (bam_belt_background.InProcessBackgroundRequests in v1). A dry run
(no robot) marks it done. WHY a leaf over the skill and not tree-side wiring (Zach, 2026-12-01): the skill owns its request; the
tree only orders skills.
"""

ID = "CaptureBackground"
KIND = "action"
PORTS = {}
MOCK_DURATION_S = 10.0
OUTPUTS = ("background_capture",)

# WHY module-level, keyed by the robot: a leaf module is stateless functions, but a stateful skill must outlive one tick; one
# capture per robot at a time (its builder is one camera's)
_ACTIVE: dict[int, object] = {}


def tick(blackboard, params):
    from robot_skills.skills.calibrate.belt_background import CaptureBackground

    robot = params.get("robot")
    if robot is None:
        blackboard["background_capture"] = "mock"
        return "SUCCESS"
    requests = getattr(robot, "background_requests", None)
    if not callable(requests):
        blackboard["last_error"] = "CaptureBackground: the driver has no background_requests()"
        return "FAILURE"
    skill = _ACTIVE.get(id(robot))
    if skill is None:
        skill = _ACTIVE[id(robot)] = CaptureBackground(requests())
    result = skill.tick()
    if result != "RUNNING":
        _ACTIVE.pop(id(robot), None)
        blackboard["background_capture"] = skill.why
        if result == "FAILURE":
            blackboard["last_error"] = f"CaptureBackground: {skill.why}"
    return result


def halt(blackboard, params):
    skill = _ACTIVE.pop(id(params.get("robot")), None)
    if skill is not None:
        skill.halt()  # cancel: the builder saves nothing
        blackboard["background_capture"] = skill.why
