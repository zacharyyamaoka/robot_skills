"""The power-on sim's hand-eye camera: one capture with non-finite marker corners is that stop's 'marker not seen', recorded, and the
stop run keeps flying (homing-fixes round 3, 2026-12-10: the unseen seed 31 aborted CollectHandEye's whole stop run at step 69 -
the hand-eye box's sim camera put marker #20's non-finite pixels into a FiducialDetection, which refuses them, and robot_msgs'
run_hw_sequence aborts on the first failing step)."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("mujoco", reason="power_on_sim imports the conveyor twin's module")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import power_on_sim as P  # noqa: E402


def _frame(*pixels):
    return SimpleNamespace(markers=[{"id": 20, "state": "used", "pixels": p} for p in pixels])


def test_non_finite_corners_are_marker_not_seen_and_recorded():
    seen = []
    frame = _frame([[1.0, 2.0]] * 4, [[math.nan, 2.0]] + [[1.0, 2.0]] * 3, [[math.inf, 0.0]] * 4)
    P.drop_non_finite_markers(frame, tag="stop_069", log=seen)
    assert [m["state"] for m in frame.markers] == ["used", "not_finite", "not_finite"]
    assert seen == [{"tag": "stop_069", "id": 20, "why": "corners not finite"}] * 2


def test_the_box_camera_is_wrapped_so_a_bad_capture_never_reaches_a_detection():
    class Camera:
        _tag = "stop_069"

        def capture(self):
            return _frame([[math.nan, 1.0]] * 4)

    box = SimpleNamespace(BH=SimpleNamespace(SimCamera=Camera))
    log = []
    P.guard_box_camera(box, log)
    P.guard_box_camera(box, log)                 # idempotent: wrapped once
    frame = box.BH.SimCamera.capture(Camera())
    assert frame.markers[0]["state"] == "not_finite" and len(log) == 1
