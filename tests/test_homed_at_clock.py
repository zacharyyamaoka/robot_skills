"""Home and ClearCameraCalibration stamp `homed_at_s`, when the arm's current zero generation began; IsBeltFeltFresh trusts only
belt touches made since then. homing-fixes round 2 (2026-12-10, re-review): with no clock (no robot.clock_s, no now_s) both
stamped epoch 0.0 (`params.get("now_s") or 0.0`), so every belt touch ever recorded counted as made since this homing. With no
clock the stamp must fail closed: None, so no touch is fresh."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from robot_skills.skills.calibrate.hand_eye_report import belt_felt_is_fresh
from robot_skills.skills.leaves import home
from robot_skills.tasks.leaves import clear_camera_calibration

OLD_TOUCHES = [{"x": x, "y": y, "z": 0.0, "stamp": 1000.0} for x, y in ((0.0, 0.0), (0.1, 0.0), (0.0, 0.1))]


@pytest.mark.parametrize("leaf", (home, clear_camera_calibration), ids=("Home", "ClearCameraCalibration"))
@pytest.mark.parametrize("params", ({}, {"now_s": None}, {"now_s": float("nan")}), ids=("no now_s", "now_s None", "now_s NaN"))
def test_no_clock_stamps_no_homing_time_and_no_old_touch_is_fresh(leaf, params):
    blackboard = {}
    assert leaf.tick(blackboard, dict(params)) == "SUCCESS"
    assert blackboard["homed_at_s"] is None, blackboard["homed_at_s"]
    assert not belt_felt_is_fresh(OLD_TOUCHES, homed_at_s=blackboard["homed_at_s"], now_s=1100.0)


@pytest.mark.parametrize("leaf", (home, clear_camera_calibration), ids=("Home", "ClearCameraCalibration"))
def test_a_clock_stamps_the_homing_time(leaf):
    blackboard = {}
    leaf.tick(blackboard, {"now_s": 2000.0})
    assert blackboard["homed_at_s"] == 2000.0
    blackboard = {}
    leaf.tick(blackboard, {"now_s": 2000.0, "robot": SimpleNamespace(clock_s=lambda: 3000.0, home=lambda: True)})
    assert blackboard["homed_at_s"] == 3000.0 and math.isfinite(blackboard["homed_at_s"])
