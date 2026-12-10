"""FitHandEye refuses by name when too few stops saw the marker (homing-fixes round 3, 2026-12-10): with a bad capture now costing
one stop instead of the whole run, a run that saw the marker at fewer than 3 stops must fail naming that, never fit on nothing."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from robot_skills.skills.leaves import fit_hand_eye


def _view(i, seen):
    return {"name": f"stop_{i:03d}", "stamp": float(i), "tool_pose": np.eye(4).tolist(),
            "corners_px": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]] if seen else None, "joints": None}


def test_fewer_than_three_seen_stops_is_a_named_refusal():
    blackboard = {}
    views = [_view(i, i < 2) for i in range(10)]
    status = fit_hand_eye.tick(blackboard, {"robot": SimpleNamespace(), "views": views})
    assert status == "FAILURE"
    assert "2 of 10" in blackboard["last_error"] and "marker" in blackboard["last_error"], blackboard["last_error"]
