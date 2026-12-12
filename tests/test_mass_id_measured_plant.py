"""IdentifyMasses on the MEASURED masses: masses and centres of mass (first moments), physical, and in the wizard on the Kt it just found
(2026-12-02, the ruler; written before the fit, never edited to pass).

Why: on the bam_fb_v2 twin carrying the measured 15c masses, the existing fit (three mass columns at the CAD centres of mass) returns
l1 = 3.46 kg against 0.294 and c2 non-positive, so the CalibrateAll wizard records IdentifyMasses as failed. The 15c bodies moved their
centres of mass (the shoulder's by 32 mm across the plane), which a mass-only model cannot represent. Measured on this file's poses
(2026-12-02): the CAD prior misses the plant's gravity by 34-69 %, and the best any three-mass CAD-COM fit can do is 1-5.5 % with
l1 3.56 kg and c2 -0.52 kg. The step this is: ladder step 4 of "Identifying the Arm's Dynamics" (the vault plan note): masses and COMs,
on the Kt the wizard found first.

The ruler. The truth is the plant's own potential energy (test_mass_id._true_gravity), never the fit's regressor, so a wrong regressor
cannot grade itself:
1. On the measured plant, `predict_gravity` from the fit matches the plant's gravity within 2 % (vector norm) at test_mass_id's ten
   unseen poses. The CAD prior misses by more than 30 %, and the best three-mass CAD-COM fit by more than 2 %: the gate needs COMs.
2. l1, l2 and c2 are all reported, each within 0.5-2x its CAD value, and each labelled "data" (the runs identify it) or "prior" (the
   CAD prior anchors it) in `evidence["mass_source"]`: gravity can be predicted right while single masses are not identified (the Codex
   goal audit, 2026-12-02). Nothing is left missing, so the round answers SUCCESS.
3. A sign flip of the board's torque fails the fit or its gate.
4. In the answered CalibrateAll wizard (Kt errors of -7 to +11 % on the boards, load-dependent friction), IdentifyMasses passes and its
   result predicts PHYSICAL gravity within 5 %. A fit that ignores the Kt the wizard found sits near 11.5 %; with Kt on J2, C1 and W1
   only (all CalibrateKt identifies), the floor is 2.5 %.

The contract the fit adds (robot_skills.skills.system_id.mass_id):
    predict_gravity(rd, estimate, positions) -> ndarray (n, len(mass_joint_names)): holding torque in N.m, physical units
and the test description with the first-moment seam: tests/fivebar_gravity_regressor.py `fivebar_description() -> (rd, config)`, the
CAD five-bar's nominal geometry and priors (test_mass_id._fivebar_copy's seam plus whatever the first moments need). Its seam is the
builder's to design; this file only calls identify_masses, predict_gravity and the description.

    env -u VIRTUAL_ENV MUJOCO_GL=egl PYTHONPATH=/home/bam/robot_skills/src:/home/bam/robot_skills/tests:/home/bam/robot_msgs/src:/home/bam/robot_behaviour_tree/src:/home/bam/robot_models/src:/home/bam/sim2real/src:/home/bam/robot_controllers/src:/home/bam/bam_ws/src/dev/bam_cad_descriptions:/home/bam/bam_ws/src/core/bam_robot_descriptions/src /home/bam/bam_ws/src/dev/bam_rack_twin/.venv/bin/python -m pytest -q -s -p no:cacheprovider /home/bam/robot_skills/tests/test_mass_id_measured_plant.py
"""

from __future__ import annotations

import importlib.util
from dataclasses import replace

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    any(importlib.util.find_spec(name) is None for name in ("mujoco", "robot_controllers", "robot_bt", "sim2real")),
    reason="the five-bar twin runs under the device-free runtime in tests/twins.py",
)

from test_mass_id import JOINTS, LINKS, TRAINING, _fivebar_copy, _run, _score_poses, _true_gravity  # noqa: E402

GATE_MEASURED = 0.02
GATE_WIZARD = 0.05
CAD_MISS = 0.30
PHYSICAL = (0.5, 2.0)


def _measured_plant_model():
    """The five-bar plant with the measured 15c masses (sim2real.masses), nominal friction: what the ruler judges against."""
    import mujoco
    from robot_controllers.bench import fivebar
    from sim2real import masses

    model = fivebar._plant_model.__wrapped__(0.0, fivebar.FivebarTruth())
    masses.apply(model)
    mujoco.mj_setConst(model, mujoco.MjData(model))
    return model


def _measured_world(monkeypatch):
    from robot_controllers.bench import fivebar
    from sim2real.hardware.fivebar_twin import FivebarWorld

    truth = fivebar.FivebarTruth()
    model = _measured_plant_model()

    def private_model(payload_kg, supplied_truth):
        assert payload_kg == 0 and supplied_truth is truth
        return model

    monkeypatch.setattr(fivebar, "_plant_model", private_model)
    return FivebarWorld(truth=truth), model


def _relative(predicted, truth):
    predicted = np.asarray(predicted, float)
    assert predicted.shape == truth.shape and np.isfinite(predicted).all(), predicted.shape
    return np.linalg.norm(predicted - truth, axis=1) / np.linalg.norm(truth, axis=1)


@pytest.fixture(scope="module")
def measured(tmp_path_factory):
    """One dithered round on the measured plant: (rd, estimate, the board's runs, the plant model)."""
    from robot_skills.skills.system_id.mass_id import identify_masses, mass_id_sequence

    from fivebar_gravity_regressor import fivebar_description

    rd, config = fivebar_description()
    assert tuple(rd.mass_joint_names) == JOINTS
    with pytest.MonkeyPatch.context() as monkeypatch:
        world, model = _measured_world(monkeypatch)
        run = _run(world, mass_id_sequence(rd, config, TRAINING))
    return rd, identify_masses(rd, (run,)), run, model


# ------------------------------------------------------------------------------------------------ 1-3: the fit on the measured plant


def test_the_bar_needs_centres_of_mass_the_cad_prior_and_any_cad_com_mass_fit_miss_it():
    cad, _ = _fivebar_copy()
    poses = _score_poses()
    truth = _true_gravity(_measured_plant_model(), poses)
    prior = np.array([cad.nominal_masses_kg[link] for link in LINKS])
    nominal = _relative([fixed + per_kg @ prior for fixed, per_kg in map(cad.gravity_terms, poses)], truth)
    rows = [cad.gravity_terms(pose) for pose in poses]
    best, *_ = np.linalg.lstsq(np.vstack([per_kg for _, per_kg in rows]),
                               np.concatenate([gravity - fixed for (fixed, _), gravity in zip(rows, truth)]), rcond=None)
    floor = _relative([fixed + per_kg @ best for fixed, per_kg in rows], truth)
    print(f"\nCAD prior: {100 * nominal.min():.1f}-{100 * nominal.max():.1f} %; best three-mass CAD-COM fit: max {100 * floor.max():.2f} % "
          f"with {dict(zip(LINKS, np.round(best, 3)))}")
    assert nominal.min() > CAD_MISS
    assert floor.max() > GATE_MEASURED


def test_on_the_measured_plant_the_fit_predicts_gravity_in_ten_unseen_poses_within_2_percent(measured):
    from robot_skills.skills.system_id.mass_id import predict_gravity

    rd, estimate, _, model = measured
    poses = _score_poses()
    errors = _relative(predict_gravity(rd, estimate, poses), _true_gravity(model, poses))
    print(f"\nmeasured plant, held-out gravity errors (%): {np.round(100 * errors, 3).tolist()}")
    assert len(errors) == 10 and errors.max() <= GATE_MEASURED


SOURCES = {"data", "prior"}


def _assert_physical_and_labelled(nominal_kg, estimate):
    """Every link's mass is reported (an empty or partial dict never passes), within 0.5-2x CAD, and labelled: `evidence["mass_source"]
    [link]` is "data" when the runs identify it, "prior" when the CAD prior anchors it (the fit's own rule, stated in its docstring).
    WHY both (the Codex goal audit, 2026-12-02): gravity prediction can be right while single masses are not identified; say which."""
    assert estimate.ok and not estimate.missing, estimate.detail
    assert set(LINKS) <= set(estimate.masses_kg), f"every link reported: {sorted(estimate.masses_kg)}"
    for link in LINKS:
        cad, mass = nominal_kg[link], estimate.masses_kg[link]
        assert PHYSICAL[0] * cad <= mass <= PHYSICAL[1] * cad, (link, mass, cad)
    sources = (estimate.evidence or {}).get("mass_source") or {}
    assert all(sources.get(link) in SOURCES for link in LINKS), sources


def test_every_link_is_reported_physical_and_labelled_data_or_prior(measured):
    rd, estimate, _, _ = measured
    sources = (estimate.evidence or {}).get("mass_source")
    print(f"\nmasses: {estimate.masses_kg}; source {sources}; missing {estimate.missing}; {estimate.detail}")
    _assert_physical_and_labelled(rd.nominal_masses_kg, estimate)


def test_an_omitted_link_or_a_missing_label_fails_that_check():
    """The check above, on hand-made estimates: it must go red for an omitted link and for an unlabelled one."""
    from robot_models.results import MassParameters

    nominal = {"l1": 0.294, "l2": 0.465, "c2": 0.122}
    labels = {"mass_source": {"l1": "data", "l2": "data", "c2": "prior"}}
    _assert_physical_and_labelled(nominal, MassParameters(ok=True, masses_kg=dict(nominal), missing=(), evidence=labels))
    for broken in (MassParameters(ok=True, masses_kg={}, missing=(), evidence=labels),
                   MassParameters(ok=True, masses_kg={"l1": 0.294, "c2": 0.122}, missing=(), evidence=labels),
                   MassParameters(ok=True, masses_kg=dict(nominal), missing=(), evidence={"mass_source": {"l1": "data", "l2": "data"}}),
                   MassParameters(ok=True, masses_kg=dict(nominal), missing=(), evidence={"mass_source": {**labels["mass_source"], "c2": "?"}})):
        with pytest.raises(AssertionError):
            _assert_physical_and_labelled(nominal, broken)


def test_a_sign_flip_of_the_boards_torque_fails_the_fit(measured):
    from robot_skills.skills.system_id.mass_id import identify_masses, predict_gravity

    rd, _, run, model = measured
    flipped = replace(run, states=[state.replace(effort=-np.asarray(state.effort)) for state in run.states])
    estimate = identify_masses(rd, (flipped,))
    if not estimate.ok or estimate.missing:
        return
    poses = _score_poses()
    assert _relative(predict_gravity(rd, estimate, poses), _true_gravity(model, poses)).max() > GATE_MEASURED


# ------------------------------------------------------------------------------------------------ 4: in the wizard, on the Kt it found


def test_in_the_answered_wizard_masses_pass_on_the_fitted_kt_and_predict_physical_gravity_within_5_percent(tmp_path_factory):
    from robot_models.results import MassParameters
    from robot_skills.skills.system_id.mass_id import predict_gravity

    from calibration_twin import SEALED, calibration_description, run_wizard

    answered = run_wizard("answered", tmp_path_factory.getbasetemp() / "calibration")
    board = answered.blackboard
    assert board["kt_outcome"] == "passed"
    assert board["masses_outcome"] == "passed", board.get("masses_outcome")
    rd, _ = calibration_description()
    estimate = MassParameters.from_dict(board["mass_parameters"])
    poses = _score_poses()
    truth = _true_gravity(_measured_plant_model(), poses)
    errors = _relative(predict_gravity(rd, estimate, poses), truth)
    no_kt = _relative(truth / np.asarray(SEALED.kt_scale), truth)  # what board-unit gravity (no Kt) would be off by
    print(f"\nwizard masses, physical gravity errors (%): {np.round(100 * errors, 3).tolist()}; a fit without Kt: ~{100 * no_kt.mean():.1f} %")
    assert no_kt.min() > GATE_WIZARD, "the gate must need the Kt the wizard found"
    assert errors.max() <= GATE_WIZARD
