"""Did this homing land where the earlier ones did?

Asks the robot `homing_repeat_verdict()` (robot_diagnostics `stock.homing_repeatability`: each joint's encoder reading at
its homing reference vs the median of its last 5 homings, frames wrapped by the encoder's power-cycle period) and keeps
the answer on the blackboard as `homing_repeat`. Fails only on `fail`: a joint's reference moved by more than the homing
is held to, so whatever was calibrated in the old frame (the hand-eye) may be off. `warn` and `not_run` (the first homing
on record, a refused homing) succeed: an alarm to look at, not a reason to recalibrate.

Zach, 2026-12-01: "if you rehome the robot and you notice that the homing location is very different from where you
thought it was, your robot may have shifted and you may need to redo the hand-eye calibration."

A robot without `homing_repeat_verdict()` (mocks, drivers that keep no homing history) succeeds, as
BoardsKeptPowerSinceHoming does without a boot report; a scenario may set `homing_repeat` itself.
"""

ID = "HomingRepeated"
KIND = "condition"
PORTS = {}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    robot = params.get("robot")
    if robot is not None and hasattr(robot, "homing_repeat_verdict"):
        blackboard["homing_repeat"] = str(robot.homing_repeat_verdict())
    return "FAILURE" if blackboard.get("homing_repeat") == "fail" else "SUCCESS"
