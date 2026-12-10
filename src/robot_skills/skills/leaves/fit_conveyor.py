"""Fit the conveyor from its captures and write the one record a viewer loads: `conveyor` (a ConveyorCalibration).

Reads the background (its depth), the ChArUco sweep (only when `use_charuco` is on) and the touch set, and hands them to
`robot.fit_conveyor(...)`, which the deployment binds to robot_skills.tasks.conveyor_record.fit_and_record (sim2real's one
shared fitter, the bam-calibration-evidence/1 folder, the joint keep-out). FAILURE when the fit is not ok.

WHY the robot binds the fitter: a skill leaf imports only vocabulary (tests/test_layers.py); the fitter and the record
writer are the composition's, the same function on the twin and the rig.

WHY no `USES` (a setup leaf, not a pick leaf): a module-level USES makes a leaf part of the pick trees' census
(tests/test_pick_bt_leaves.py, the tree folders of test_bt_subtree_scenarios / test_two_loops_split) and of the
two-loop split's wiring check, and USES names what a leaf takes from the wiring table with `take_parts`; this leaf
takes nothing from it, only the cell's `robot` (the PowerOn / CalibrateConveyor composition), as move_belt.py does.
"""

ID = "FitConveyor"
KIND = "action"
PORTS = {
    "background": {"type": "CalibrationCapture", "description": "the empty-belt map (its depth)"},
    "charuco": {"type": "CalibrationCapture", "description": "the swept board, used only when use_charuco is on"},
    "use_charuco": {"type": "bool", "default": "false", "description": "fit the ChArUco sweep too"},
    "touch_set": {"type": "CalibrationCapture", "description": "the contacts"},
    "conveyor": {"type": "ConveyorCalibration", "direction": "output", "description": "the fit and its record folder"},
}
MOCK_DURATION_S = 5.0


def tick(blackboard, params):
    robot = params.get("robot")
    if robot is None:
        return "SUCCESS", {"conveyor": None}
    use = params.get("use_charuco")
    use = use is True or (isinstance(use, str) and use.strip().lower() in ("true", "1", "on", "yes"))
    result = robot.fit_conveyor(background=params.get("background"), charuco=params.get("charuco") if use else None,
                                touch_set=params.get("touch_set"))
    return ("SUCCESS" if result.ok else "FAILURE"), {"conveyor": result}
