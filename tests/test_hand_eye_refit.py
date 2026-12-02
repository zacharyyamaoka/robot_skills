"""FitHandEye's second pass: refit once without the stops the left-out grade flags (Dec 2, after the sim proof).

WHY: on the bam_fb_v2 twin, fitting on all 38 face-on stops put the worst belt pick place 0.64 mm off (median over 8
hidden truths); refitting without the stops whose left-out error was over 3x the median gave 0.47 mm: better on 5 of 8,
the same on the 3 where nothing was flagged (box hand_eye_calibration_agent, analysis/hand-eye-subtree-2026-12-02.md). The cause was one stop where the arm itself
was 1.2 mm off. Zach's "fit on all" (2026-12-02: "I prefer to overfit to reality") still holds as the first pass and
the grade; the second pass only drops a stop the arm's own model disagrees with.

Frozen before the code. Reuses the acceptance file's toy arm and views.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_hand_eye_calibration as T  # noqa: E402

from robot_skills.skills.calibrate.hand_eye_fit import HandEyeFit, fit_hand_eye  # noqa: E402


def _belt_error_mm(camera) -> float:
    """Where the fitted camera puts belt points it sees through the true one: the worst miss, mm."""
    xs, ys = np.meshgrid(np.linspace(-0.49, -0.19, 7), np.linspace(-0.07, 0.06, 4))
    belt = np.column_stack([xs.ravel(), ys.ravel(), np.full(xs.size, 0.02)])
    relocate = np.asarray(camera, float) @ np.linalg.inv(T.TRUE_CAMERA)
    moved = belt @ relocate[:3, :3].T + relocate[:3, 3]
    return 1e3 * float(np.linalg.norm(moved - belt, axis=1).max())


def _fit(views, **kwargs):
    return fit_hand_eye(views, intrinsics=T.INTRINSICS, mount=T.MOUNT, camera_prior=T.CAMERA_NOMINAL, **kwargs)


def test_a_stop_the_model_disagrees_with_is_left_out_of_the_installed_fit():
    plan = T._plan()
    bad = plan.stops[7].name
    views = T._views(plan, bad=bad, bad_px=8.0)
    on_all = _fit(views, drop_over_median=None)
    refit = _fit(views)
    assert refit.dropped == (bad,)
    assert refit.stops_used == len(views) - 1 and on_all.stops_used == len(views)
    rows = {row["name"]: row for row in refit.rows}
    assert rows[bad]["seen"] and rows[bad]["flagged"] and not rows[bad]["used"]
    assert all(row["used"] and not row["flagged"] for name, row in rows.items() if name != bad)
    # the grade is the fit-on-all pass's, so the dropped stop still shows its left-out error
    assert rows[bad]["left_out_mm"] == {r["name"]: r for r in on_all.rows}[bad]["left_out_mm"]
    # and the installed camera is closer to the truth at the belt
    assert _belt_error_mm(refit.camera) < _belt_error_mm(on_all.camera)
    assert HandEyeFit.from_dict(refit.to_dict()).to_dict() == refit.to_dict()


def test_a_clean_world_drops_nothing():
    plan = T._plan()
    fit = _fit(T._views(plan))
    assert fit.dropped == () and fit.stops_used == len(plan.stops)
    assert all(row["used"] and not row["flagged"] for row in fit.rows)


def test_many_flagged_stops_mean_the_model_is_wrong_so_nothing_is_dropped():
    """Over a quarter flagged is not one bad stop: keep them all and let the gates judge."""
    plan = T._plan()
    names = [stop.name for stop in plan.stops]
    views = T._views(plan)
    shifted = set(names[: len(names) // 3])
    views = [type(v)(name=v.name, stamp=v.stamp, tool_pose=v.tool_pose,
                     corners_px=np.asarray(v.corners_px) + (np.array([6.0, -6.0]) if v.name in shifted else 0.0))
             for v in views]
    fit = _fit(views)
    assert fit.dropped == () and fit.stops_used == len(views)


def test_the_stops_seen_gate_counts_seen_stops_not_the_installed_ones():
    plan = T._plan()
    bad = plan.stops[7].name
    report = T.check_hand_eye(_fit(T._views(plan, bad=bad, bad_px=8.0)), plan, T._touches(T.NOW_S - 600.0),
                              T._belt_look(0.0), gates=T.HandEyeGates(), now_s=T.NOW_S)
    assert report.gates["stops_seen"]["value"] == len(plan.stops)
