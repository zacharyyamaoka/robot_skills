"""Is this setting off? SUCCESS when `value` is false, "false", "0", empty or missing; FAILURE when it is on.

WHY (the conveyor calibration subtree, 2026-12-02: the ChArUco sweep is "optional and OFF for now: a tree setting, default
off"): `Fallback(IsOff use_charuco, IsCaptureValid charuco, CaptureCharucoSweep)` skips an optional branch unless the
caller turns it on, and a missing setting reads as off, so the default needs no value anywhere. A condition, not a script:
the engine does not grow (robot_bt engine.py), and BT.CPP's ScriptCondition is not in it.

WHY no `USES` (a setup leaf, not a pick leaf): a module-level USES makes a leaf part of the pick trees' census
(tests/test_pick_bt_leaves.py, the tree folders of test_bt_subtree_scenarios / test_two_loops_split) and of the
two-loop split's wiring check, and USES names what a leaf takes from the wiring table with `take_parts`; this leaf
takes nothing from it, only the cell's `robot` (the PowerOn / CalibrateConveyor composition), as move_belt.py does.
"""

ID = "IsOff"
KIND = "condition"
PORTS = {"value": {"type": "", "description": "the setting; missing, false, \"false\", \"0\" or \"\" is off"}}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    value = params.get("value")
    on = value is True or (isinstance(value, (int, float)) and not isinstance(value, bool) and value != 0) or (
        isinstance(value, str) and value.strip().lower() not in ("", "false", "0", "off", "no"))
    return "FAILURE" if on else "SUCCESS"
