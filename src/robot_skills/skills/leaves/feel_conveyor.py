"""Feel the conveyor: touch many spots across the pick area and both rails (tops and inner side faces), and return the
contacts as a calibration capture on `touch_set`.

The plan is skills/calibrate/conveyor_touch_plan.py's pure `plan_conveyor_touches(robot.conveyor_nominal(),
robot.touch_reach, robot.touch_layout())`: a belt grid plus each rail's tops and side faces, every candidate asked of the
arm's reach. The robot flies the admitted touches (`robot.run_touch_off(spec)` -> one touch_off call per touch, the same
TouchOffController on the twin and the rig) and keeps the set (`robot.keep_touch_set(document)` -> its path). FAILURE when
fewer than 3 belt contacts came back (a belt needs a plane).

WHY many spots and the rails (Zach 2026-12-02, after the real homing touched the belt 3 times: "You should have touched more
spots on the conveyor belt and you should have also touched the edges railings"). WHY the joints at EVERY contact: the
record's joint keep-out is fitted from them (skills/calibrate/touch_set.py).

WHY no `USES` (a setup leaf, not a pick leaf): a module-level USES makes a leaf part of the pick trees' census
(tests/test_pick_bt_leaves.py, the tree folders of test_bt_subtree_scenarios / test_two_loops_split) and of the
two-loop split's wiring check, and USES names what a leaf takes from the wiring table with `take_parts`; this leaf
takes nothing from it, only the cell's `robot` (the PowerOn / CalibrateConveyor composition), as move_belt.py does.
"""

ID = "FeelConveyor"
KIND = "action"
PORTS = {"touch_set": {"type": "CalibrationCapture", "direction": "output", "description": "the contacts, with their joints"}}
MOCK_DURATION_S = 300.0


def tick(blackboard, params):
    from robot_skills.skills.calibrate.calibration_capture import CalibrationCapture
    from robot_skills.skills.calibrate.conveyor_touch_plan import plan_conveyor_touches
    from robot_skills.skills.calibrate.touch_set import touch_set_document

    robot = params.get("robot")
    if robot is None:
        return "SUCCESS", {"touch_set": None}
    context = dict(robot.calibration_context())
    plan = plan_conveyor_touches(robot.conveyor_nominal(), robot.touch_reach, robot.touch_layout())
    spec = plan.spec(**robot.touch_settings())
    calls, runs = robot.run_touch_off(spec)
    doc = touch_set_document(spec, calls, joint_names=robot.joint_names, refused=plan.refused, runs=runs,
                             stamp_utc=context["now_utc"], where=getattr(robot, "name", ""))
    belt = doc["by_surface"].get("belt", 0)
    path = robot.keep_touch_set(doc)
    if belt < 3:
        return "FAILURE", {"touch_set": None}
    capture = CalibrationCapture("touch", stamp_utc=context["now_utc"], valid_on={"homed": context["homed"]}, path=str(path),
                                 count=sum(doc["by_surface"].values()),
                                 detail=", ".join(f"{v} {k}" for k, v in sorted(doc["by_surface"].items())))
    return "SUCCESS", {"touch_set": capture}
