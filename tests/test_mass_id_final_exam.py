"""The final exam for IdentifyMasses' masses-and-COMs fit: scored once, on what the fit's design never saw (2026-12-02).

Why a second exam: the fit's prior (its shape and numbers, and the data / prior rule) was chosen while looking at the measured 15c plant's
true masses and at test_mass_id's ten unseen poses, so test_mass_id_measured_plant.py became development validation (the Codex goal
audit, 2026-12-02). This file was written by the dispatcher and run once after the prior was frozen (05170ad); the fit is not retuned against it.
If it fails, that is the result.

A. Fresh poses on the measured plant: ten poses from an independent seed (not test_mass_id's 512), the same box about home.
B. A second hidden plant: the CAD five-bar with every moving body's mass scaled and centre of mass moved by a sealed draw (masses
   x0.80-1.25, centres of mass +-20 mm per axis, seed below). The CAD prior must miss it; the frozen fit must match it.
Both: predicted gravity within 2 % (vector norm) at every fresh pose, and l1, l2, c2 reported, physical and labelled data / prior.
The truth is each plant's own potential energy (test_mass_id._true_gravity).
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    any(importlib.util.find_spec(name) is None for name in ("mujoco", "robot_controllers", "robot_bt", "sim2real")),
    reason="the five-bar twin runs under the device-free runtime in tests/twins.py",
)

from test_mass_id import HOME_DEG, TRAINING, _run, _true_gravity  # noqa: E402
from test_mass_id_measured_plant import (  # noqa: E402
    GATE_MEASURED, _assert_physical_and_labelled, _measured_plant_model, _relative,
)

EXAM_POSE_SEED = 20261203
HIDDEN_PLANT_SEED = 7_340_211
CAD_MISS_HIDDEN = 0.05


def _exam_poses():
    rng = np.random.default_rng(EXAM_POSE_SEED)
    offsets = rng.uniform([-12, -10, -11, -17, -9, 0], [12, 10, 11, 17, 9, 0], (10, 6))
    return np.deg2rad(np.asarray(HOME_DEG) + offsets)


def _hidden_plant_model():
    """The CAD plant with every moving body's mass and centre of mass moved by the sealed draw."""
    import mujoco
    from robot_controllers.bench import fivebar

    model = fivebar._plant_model.__wrapped__(0.0, fivebar.FivebarTruth())
    rng = np.random.default_rng(HIDDEN_PLANT_SEED)
    moving = [body for body in range(model.nbody) if model.body_parentid[body] != 0 and model.body_mass[body] > 0]
    for body in moving:
        factor = rng.uniform(0.80, 1.25)
        model.body_mass[body] *= factor
        model.body_inertia[body] *= factor
        model.body_ipos[body] += rng.uniform(-0.020, 0.020, 3)
    mujoco.mj_setConst(model, mujoco.MjData(model))
    return model


def _fit_on(monkeypatch, model):
    from robot_controllers.bench import fivebar
    from robot_skills.skills.system_id.mass_id import identify_masses, mass_id_sequence
    from sim2real.hardware.fivebar_twin import FivebarWorld

    from fivebar_gravity_regressor import fivebar_description

    truth = fivebar.FivebarTruth()

    def private_model(payload_kg, supplied_truth):
        assert payload_kg == 0 and supplied_truth is truth
        return model

    monkeypatch.setattr(fivebar, "_plant_model", private_model)
    rd, config = fivebar_description()
    run = _run(FivebarWorld(truth=truth), mass_id_sequence(rd, config, TRAINING))
    return rd, identify_masses(rd, (run,))


def _cad_prediction(rd, poses):
    from test_mass_id import LINKS

    masses = np.array([rd.nominal_masses_kg[link] for link in LINKS])
    return [fixed + per_kg @ masses for fixed, per_kg in map(rd.gravity_terms, poses)]


@pytest.mark.parametrize("plant", ["measured_15c", "hidden_perturbation"])
def test_the_frozen_fit_predicts_gravity_on_fresh_poses_within_2_percent(monkeypatch, plant):
    from robot_skills.skills.system_id.mass_id import predict_gravity

    model = _measured_plant_model() if plant == "measured_15c" else _hidden_plant_model()
    rd, estimate = _fit_on(monkeypatch, model)
    poses = _exam_poses()
    truth = _true_gravity(model, poses)
    cad = _relative(_cad_prediction(rd, poses), truth)
    errors = _relative(predict_gravity(rd, estimate, poses), truth)
    sources = (estimate.evidence or {}).get("mass_source")
    print(f"\n{plant}: CAD prior {100 * cad.min():.1f}-{100 * cad.max():.1f} %; fit {np.round(100 * errors, 3).tolist()} %; "
          f"masses {estimate.masses_kg}; source {sources}")
    assert cad.min() > CAD_MISS_HIDDEN, "the hidden plant must break the CAD prior"
    _assert_physical_and_labelled(rd.nominal_masses_kg, estimate)
    assert len(errors) == 10 and errors.max() <= GATE_MEASURED
