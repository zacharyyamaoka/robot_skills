"""A calibration check passes a drive only on held-out evidence it actually scored (2026-12-02). A fit with no independent measurement, or
with only measurements it cannot score (a zero or non-finite rise), is unvalidated and must turn the check red, never pass by default.

The Codex goal audit of the CalibrateKt work (2026-12-02) reproduced it: `check_kt(None, {'drives': {'joint': {'kt_scale': 1.01}}}, (), (),
plan={'joints': ['joint'], 'check': [False, True]}, mass_kg=.5)` returned passed=True with held_out_poses=0, "a drive with a training fit
but no usable independent measurements can pass this way". The sibling in CalibrateFriction: a drive with a fit whose recording is missing
was skipped, so the others passed the check for it.

Device-free and instant: the checks run on hand-made collections (the readers they call are replaced by the collection itself).
"""

from __future__ import annotations

import numpy as np
import pytest

from robot_skills.skills.system_id import friction_id, kt_scale

# ------------------------------------------------------------------------------------------------ CalibrateKt's check

JOINTS = ("a", "b")
SCALES = {"a": 1.10, "b": 0.90}
CHECK = [False, False, True, True]  # poses 0, 1 train; 2, 3 held out
FIT = {"drives": {joint: {"kt_scale": scale} for joint, scale in SCALES.items()}}
PLAN = {"joints": list(JOINTS), "check": CHECK}


def _collection():
    """Three cycles at each of four poses; the board reports model / scale exactly (a normally passing capture)."""
    pose = np.repeat(np.arange(len(CHECK)), 3)
    model = np.stack([1.0 + 0.2 * pose, 0.6 + 0.1 * pose], axis=1)
    reported = model / np.array([SCALES[joint] for joint in JOINTS])
    return reported, model, pose


def _check(monkeypatch, reported, model, pose, plan=PLAN):
    monkeypatch.setattr(kt_scale, "kt_differences", lambda *args, **kwargs: (reported, model, pose))
    return kt_scale.check_kt(None, FIT, (), (), plan=plan, mass_kg=0.5)


def test_a_normally_passing_kt_capture_passes(monkeypatch):
    result = _check(monkeypatch, *_collection())
    assert result["passed"], result["failures"]
    assert all(result["drives"][joint]["held_out_poses"] == 2 for joint in JOINTS)


def test_the_audits_reproduction_fails_a_fit_no_held_out_pose_measured():
    result = kt_scale.check_kt(None, {"drives": {"joint": {"kt_scale": 1.01}}}, (), (), plan={"joints": ["joint"], "check": [False, True]},
                               mass_kg=0.5)
    assert result["passed"] is False
    assert any("joint" in failure and "held-out" in failure for failure in result["failures"]), result["failures"]


def test_dropping_one_drives_held_out_rows_from_a_passing_capture_fails_that_drive(monkeypatch):
    reported, model, pose = _collection()
    reported = reported.copy()
    reported[pose >= 2, 0] = np.nan  # drive a's held-out captures missing; b's intact
    result = _check(monkeypatch, reported, model, pose)
    assert result["passed"] is False
    assert any(failure.startswith("a:") for failure in result["failures"]), result["failures"]
    assert not any(failure.startswith("b:") for failure in result["failures"]), result["failures"]


def test_dropping_every_held_out_row_fails(monkeypatch):
    reported, model, pose = _collection()
    keep = pose < 2
    result = _check(monkeypatch, reported[keep], model[keep], pose[keep])
    assert result["passed"] is False
    assert {failure.split(":")[0] for failure in result["failures"]} >= set(JOINTS), result["failures"]


@pytest.mark.parametrize("measured", [0.0, np.inf, -np.inf])
def test_a_held_out_pose_it_cannot_score_fails_the_drive(monkeypatch, measured):
    reported, model, pose = _collection()
    reported, model = reported.copy(), model.copy()
    reported[pose == 2, 0] = measured
    if measured == 0.0:
        model[pose == 2, 0] = 0.0  # 0 predicted against 0 measured: no relative error to score, never a pass
    result = _check(monkeypatch, reported, model, pose)
    assert result["passed"] is False
    assert any(failure.startswith("a:") for failure in result["failures"]), result["failures"]


# ------------------------------------------------------------------------------------------------ CalibrateFriction's check


class _Run:
    def __init__(self, name):
        self.name, self.states = name, [object()]


def _friction_check(monkeypatch, runs):
    """Two drives fitted alike; whichever has a run is scored on a synthetic held-out sweep the fit predicts to the board."""
    joints = ("a", "b")
    speed, n = 0.2, 40
    qd = np.concatenate([np.full(n, speed), np.full(n, -speed)])
    q = np.linspace(-0.1, 0.1, 2 * n)
    found = {"coulomb_nm": 0.5, "load_coeff": 0.05, "viscous_nm_s_rad": 0.2, "static_nm": 0.6, "local_gravity": [0.0, 0.0]}

    from sim2real.fit import load_friction

    effort = load_friction.predict_torque(np.zeros((2 * n, 1)), [0.5], [0.05], [0.2], qd[:, None])[:, 0]
    monkeypatch.setattr(friction_id, "_sweep", lambda run, *args: (None, q, qd, effort))
    monkeypatch.setattr(friction_id, "_drive_model", lambda rd, entry, j: (lambda q: np.zeros((len(q), 1)),
                                                                            lambda q: np.zeros((len(q), 1, 2))))
    plan = {"joints": list(joints), "span_rad": 0.2, "moving_rad_s": 0.02,
            "drives": [{"drive": drive, "held_out_speed": speed, "poses": [[0.0, 0.0]]} for drive in joints]}
    fit = {"drives": {drive: dict(found) for drive in joints}, "failures": []}
    prior = {drive: {"coulomb_nm": 1.0, "viscous_nm_s_rad": 0.0} for drive in joints}
    return friction_id.check_friction(None, fit, runs, plan=plan, prior=prior)


def test_a_friction_capture_with_every_drives_sweep_passes(monkeypatch):
    result = _friction_check(monkeypatch, [_Run("friction a"), _Run("friction b")])
    assert result["passed"], result["failures"]


def test_a_fitted_drive_whose_recording_is_missing_fails_the_friction_check(monkeypatch):
    result = _friction_check(monkeypatch, [_Run("friction a")])
    assert result["passed"] is False
    assert any(failure.startswith("b:") for failure in result["failures"]), result["failures"]
