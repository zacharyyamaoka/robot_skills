"""Did every motor board keep power since the robot was homed?

Succeeds when the boards report the same boot as when last seen: each board's uptime counter advanced by the host's
elapsed time and its identity is unchanged (robot_diagnostics `stock.boot`: a board's millisecond counter and uuid). A
USB adapter unplugged and replugged without cutting the boards' power passes, so the robot keeps its homed state.

Fails when the robot says a board REBOOTED, is a DIFFERENT_BOARD, or it cannot tell (UNKNOWN: no record, a counter
wrap, a firmware without the counter); HandlePowerCycle then clears `homed`, so the robot re-homes. UNKNOWN fails safe.
A condition only reads: it never raises the flag itself (the robot's own answer is kept as `board_boot`, as
IsPowerCycleFlagSet keeps `detect_power_cycle()`'s).

Zach, 2026-11-30: "if the board is still on the same time stamp since it was last turned on then you know the board
didn't lose power ... This is a simple conditional check you can add to the behaviour tree that determines whether to
re-home or not."

With a robot attached (`params["robot"]`) that has `board_boot_verdict()` (returns SAME_BOOT, REBOOTED, DIFFERENT_BOARD
or UNKNOWN), the robot is asked and the answer is kept on the blackboard as `board_boot`. Without one (mocks), a
scenario may set `board_boot` itself; missing means no board report, so the leaf succeeds and leaves the decision to
the Power Cycle Flag as before.
"""

ID = "BoardsKeptPowerSinceHoming"
KIND = "condition"
PORTS = {}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    robot = params.get("robot")
    if robot is not None and hasattr(robot, "board_boot_verdict"):
        blackboard["board_boot"] = str(robot.board_boot_verdict())
    verdict = blackboard.get("board_boot")
    return "SUCCESS" if verdict is None or verdict == "SAME_BOOT" else "FAILURE"
