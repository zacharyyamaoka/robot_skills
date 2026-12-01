"""Has someone asked the robot to stop what it is doing?

Succeeds when a stop is requested: the operator's stop button, a supervisor, an e-stop that is about to latch. With a
robot attached that can tell (`robot.stop_requested()`), its answer raises the blackboard's `stop_requested`; otherwise
the blackboard alone decides. Under a ReactiveSequence (inverted) it is checked on every tick, so a stop halts the long
action after it: PickUntilStopped halts the PickLoop, whose cancel still places a held object and ends at ready.
A requested stop is a graceful stop, not an e-stop: the e-stop is the drives' own circuit, never a tree.
"""

ID = "StopRequested"
KIND = "condition"
PORTS = {}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    robot = params.get("robot")
    asked = getattr(robot, "stop_requested", None)
    if callable(asked) and asked():
        blackboard["stop_requested"] = True
    return "SUCCESS" if blackboard.get("stop_requested") is True else "FAILURE"
