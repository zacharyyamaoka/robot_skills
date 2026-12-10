"""Sweep a ChArUco board under the cameras on the belt and return the frames as a calibration capture on `charuco`.

The plan is skills/calibrate/conveyor_sweep.py's static HwCommandSequence (belt jogs, detector waits, capture bursts) over
`robot.charuco_cameras()`; `robot.run_charuco_sweep(sequence)` plays it and returns the capture (kind "charuco": every
detected corner of every frame in the arm's frame through the hand-eye, the board's thickness). OFF by default: the
CalibrateConveyor tree reaches it only when its `use_charuco` setting is on (Zach 2026-12-02: "not charuco board for now").

WHY no `USES` (a setup leaf, not a pick leaf): a module-level USES makes a leaf part of the pick trees' census
(tests/test_pick_bt_leaves.py, the tree folders of test_bt_subtree_scenarios / test_two_loops_split) and of the
two-loop split's wiring check, and USES names what a leaf takes from the wiring table with `take_parts`; this leaf
takes nothing from it, only the cell's `robot` (the PowerOn / CalibrateConveyor composition), as move_belt.py does.
"""

ID = "CaptureCharucoSweep"
KIND = "action"
PORTS = {"charuco": {"type": "CalibrationCapture", "direction": "output", "description": "the swept board's frames"}}
MOCK_DURATION_S = 60.0


def tick(blackboard, params):
    from robot_skills.skills.calibrate.conveyor_sweep import charuco_conveyor_sweep_sequence

    robot = params.get("robot")
    if robot is None:
        return "SUCCESS", {"charuco": None}
    sequence = charuco_conveyor_sweep_sequence(robot.charuco_cameras())
    capture = robot.run_charuco_sweep(sequence)
    if capture is None:
        return "FAILURE"
    return "SUCCESS", {"charuco": capture}
