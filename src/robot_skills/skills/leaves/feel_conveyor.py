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


def retry_pressed_unread(robot, plan, spec, calls, runs):
    """More flights (up to the layout's retry_rounds) for each touch that stopped on press_timeout with no contact, each from the
    next nearby point on the same surface the arm admits (conveyor_touch_plan.retry_candidates); the retries join the set as
    touches of their own. (spec, calls, runs, refused).

    WHY only when every planned touch has its call (homing-fixes round 2, 2026-12-10): a robot that flies the set as one run
    aborts it on a press timeout ([ba1256]: "capped short, then lift and abort") and returns the rest unflown - that abort
    stands, nothing is retried. A robot that flies each touch as its own run (the sim cells) gets its far touches back within
    the same force bounds instead of raising max_force_n."""
    from dataclasses import replace

    from robot_skills.skills.calibrate.conveyor_touch_plan import retry_touches

    refused = list(plan.refused)
    if not getattr(plan.layout, "replan_unread", False):
        return spec, calls, runs, refused      # off unless the cell opts in (TouchLayout.replan_unread's WHY)
    # WHY screen an early read (homing-fixes round 2, 2026-12-10): under the restored force ceiling the sim's seed 23 lt2 stalled
    # in free air and its stall-gated line tripped 5.9 mm into a 20 mm standoff - nothing there; the fit took it as the rail top
    # (1.43 mm off). A read in under half the planned standoff is not the drawn surface (the cell's tolerance is millimetres): the
    # row stays, screened (no contact, so nothing fits it), and the touch is retried like one that pressed unread.
    import re

    expected = dict(plan.expected)

    def screen(flown, flown_calls):
        out = list(flown_calls)
        for i, (t, c) in enumerate(zip(flown, out)):
            at = expected.get(re.sub(r"r\d+$", "", t.name) if t.name not in expected else t.name)
            if c is not None and at and c.get("contact_s_m") is not None and float(c["contact_s_m"]) < 0.5 * at:
                out[i] = {**c, "contact_s_m": None, "contact_q_rad": None,
                          "screened": f"read at {1e3 * float(c['contact_s_m']):.1f} mm of a {1e3 * at:.0f} mm standoff",
                          "out": {**c["out"], "stopped_by": "screened_early"}}
        return out

    calls = screen(spec.touches, calls)
    if len(calls) != len(spec.touches) or any(c is None for c in calls):
        return spec, calls, runs, refused      # an aborted run: screened, never retried (the docstring's WHY)
    unread = lambda c: c.get("contact_s_m") is None and (c.get("out") or {}).get("stopped_by") in ("press_timeout", "screened_early")  # noqa: E731
    # each still-unread touch, by its ORIGINAL name (a retry's retries are candidates of the touch it stands in for)
    failed = [t for t, c in zip(spec.touches, calls) if unread(c)]
    tried: dict[str, int] = {}
    touches = list(spec.touches)
    for _ in range(max(0, int(plan.layout.retry_rounds))):
        if not failed:
            break
        retries, gone = retry_touches(robot.conveyor_nominal(), failed, robot.touch_reach, spec.max_travel_m, plan.layout, tried)
        refused += gone
        if not retries:
            failed = []
            break
        more, more_runs = robot.run_touch_off(replace(spec, touches=tuple(retries)))
        more = screen(retries, list(more))
        more_runs = list(more_runs or []) if len(more_runs or []) == len(more) else [""] * len(more)
        runs = runs if len(runs) == len(calls) else [""] * len(calls)
        touches += retries
        calls, runs = calls + more, runs + more_runs
        by_name = {t.name: t for t in failed}
        failed = [by_name[r.name.rsplit("r", 1)[0]] for r, c in zip(retries, more) if c is None or unread(c)]
    for t in failed:
        refused.append((t.name, t.surface, t.start_xyz_m, "pressed without reading, and so did every nearby retry flown"))
    return replace(spec, touches=tuple(touches)), calls, runs, refused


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
    spec, calls, runs, refused = retry_pressed_unread(robot, plan, spec, list(calls), list(runs or []))
    doc = touch_set_document(spec, calls, joint_names=robot.joint_names, refused=refused, runs=runs,
                             stamp_utc=context["now_utc"], where=getattr(robot, "name", ""))
    belt = doc["by_surface"].get("belt", 0)
    path = robot.keep_touch_set(doc)
    if belt < 3:
        return "FAILURE", {"touch_set": None}
    capture = CalibrationCapture("touch", stamp_utc=context["now_utc"], valid_on={"homed": context["homed"]}, path=str(path),
                                 count=sum(doc["by_surface"].values()),
                                 detail=", ".join(f"{v} {k}" for k, v in sorted(doc["by_surface"].items())))
    return "SUCCESS", {"touch_set": capture}
