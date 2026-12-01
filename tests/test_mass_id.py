"""C4 acceptance on two five-bar twins with hidden link masses.

Device-free run from any directory:

    CAPMIG_DEPENDENCIES=/home/bam/worktrees/capmig/verification/wave3-base bash /tmp/capmig-run-lane /home/bam/worktrees/capmig/C4 robot_skills tests/test_mass_id.py

The same pure plan must predict gravity torque within 5% in vector norm at
each of ten unseen poses. Static holds at the same training poses must fail.
Only the test sees the hidden body masses and simulator state.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
import importlib.util
import math
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest

from purity import names_in
from twins import copy_for, open_twin


JOINTS = ("revolute_3", "revolute_6", "revolute_7", "revolute_11", "revolute_14", "revolute_17")
LINKS = ("l1", "l2", "c2")
HOME_DEG = (0.0, 18.85, 40.91, 27.61, 90.0, 0.0)  # stock five-bar bench home
TRAIN_OFFSETS_DEG = (
    (-10, -6, -10, -12, -8, 0),
    (7, -9, 4, 7, 9, 0),
    (-4, 3, -11, 16, 0, 0),
    (11, 2, 8, -16, -6, 0),
    (-8, 9, 4, 10, 7, 0),
    (0, -4, 8, -7, 3, 0),
    (4, 7, -6, 1, -3, 0),
    (3, 10, 10, -3, -2, 0),
)
TRAINING = tuple(tuple(map(float, np.deg2rad(pose))) for pose in np.asarray(HOME_DEG) + TRAIN_OFFSETS_DEG)
GATE = 0.05
CAPS_NM = (12.5, 12.5, 12.5, 1.0174, 1.0174, 1.0174)  # FivebarTruth.torque_cap_nm


@dataclass(frozen=True)
class _MassDescription:
    """A nominal description and the missing public closed-chain regressor seam.

    Joint vectors follow mass_joint_names. gravity_terms gives the unchanged
    links' torque and one N·m/kg column per key in nominal_masses_kg, in order.
    These are nominal geometry and priors, never the plant or the hidden fit.
    """

    description: object
    nominal_masses_kg: Mapping[str, float]
    _terms: Callable[..., tuple[np.ndarray, np.ndarray]]
    mass_joint_names = JOINTS

    def __getattr__(self, name):
        return getattr(self.description, name)

    def gravity_terms(self, positions):
        return self._terms(positions)


def _pure_copy():
    from robot_msgs.control import JointTable, Servo
    from robot_msgs.robot import RobotConfig
    from robot_msgs.trajectory import JointLimits

    config = RobotConfig.for_hardware("synthetic five-bar", JointTable(joints={
        joint: Servo(can_id=index + 11) for index, joint in enumerate(JOINTS)
    }))
    limits = JointLimits(joint_names=JOINTS, min_position=[-2.8] * 6, max_position=[2.8] * 6,
                         max_velocity=[1.0] * 6, max_effort=CAPS_NM)
    # A pure test can supply geometry as a function without loading the twin.
    geometry = SimpleNamespace(
        name="bam_fb_v2",
        joints={joint: SimpleNamespace(effort=cap, velocity=1.0) for joint, cap in zip(JOINTS, CAPS_NM)},
        joint_limits=lambda: limits,
    )
    masses = MappingProxyType(dict(zip(LINKS, (0.3, 0.46, 0.12), strict=True)))
    columns = np.zeros((6, 3))
    columns[1:4] = np.eye(3)
    rd = _MassDescription(geometry, masses, lambda _position: (np.zeros(6), columns.copy()))
    return rd, config


def test_mass_plan_is_pure_and_reproducible():
    from robot_msgs.control import JointCommandSequence
    from robot_skills.skills.system_id import mass_id

    rd, config = _pure_copy()
    first = mass_id.mass_id_sequence(rd, config, TRAINING)
    second = mass_id.mass_id_sequence(rd, config, TRAINING)
    assert isinstance(first, JointCommandSequence)
    assert first.to_dict() == second.to_dict()
    assert names_in(Path(mass_id.__file__).read_text()) == ([], [])


def test_missing_measurements_do_not_invent_masses():
    from robot_models.results import MassParameters
    from robot_skills.skills.system_id.mass_id import identify_masses

    rd, _ = _pure_copy()
    result = identify_masses(rd, ())
    assert isinstance(result, MassParameters)
    assert not result.ok and not result.masses_kg
    assert set(result.missing) == set(LINKS)


twin = pytest.mark.skipif(
    any(importlib.util.find_spec(name) is None for name in ("mujoco", "robot_controllers")),
    reason="five-bar physics uses the device-free runtime in tests/twins.py",
)


def _fivebar_copy():
    import mujoco
    from robot_controllers.bench import fivebar

    rd, config = copy_for("fivebar")
    assert config.joints.names == JOINTS
    model = fivebar.load_model(nominal=True)
    chain = fivebar._Chain(model)
    gravity = fivebar.fivebar_feedforward("gravity")
    ids = [model.body(link).id for link in LINKS]
    nominal = model.body_mass[ids].copy()
    zero = np.zeros(6)
    jacobian = np.empty((3, model.nv))

    def terms(positions):
        _, _, _, basis = chain.state(positions, zero, zero)
        columns = []
        for body in ids:
            mujoco.mj_jacBodyCom(model, chain.data, jacobian, None, body)
            columns.append(-model.opt.gravity @ jacobian @ basis)
        per_kg = np.column_stack(columns)
        return gravity(positions, zero, zero) - per_kg @ nominal, per_kg

    return _MassDescription(rd, MappingProxyType(dict(zip(LINKS, nominal, strict=True))), terms), config


def acceptance_plan():
    """Build a whole calibration plan from nominal inputs for the dispatcher."""
    from robot_skills.skills.system_id.mass_id import mass_id_sequence

    rd, config = _fivebar_copy()
    return mass_id_sequence(rd, config, TRAINING), rd


def _hidden_fivebar(monkeypatch, factors):
    import mujoco
    from robot_controllers.bench import fivebar
    from sim2real.hardware.fivebar_twin import FivebarWorld

    @dataclass(frozen=True)
    class MassTruth(fivebar.FivebarTruth):
        link_mass_factors: tuple[float, ...] = factors

    truth = MassTruth()
    model = fivebar.load_model(truth=truth)
    for link, factor in zip(LINKS, truth.link_mass_factors, strict=True):
        body = model.body(link).id
        model.body_mass[body] *= factor
        model.body_inertia[body] *= factor
    mujoco.mj_setConst(model, mujoco.MjData(model))

    def private_model(payload_kg, supplied_truth):
        assert payload_kg == 0 and supplied_truth is truth
        return model

    # WHY inject before reset: the stock truth record has no link masses and
    # its factory caches immutable models. No public copy carries these factors.
    monkeypatch.setattr(fivebar, "_plant_model", private_model)
    return FivebarWorld(truth=truth), model


def _score_poses():
    rng = np.random.default_rng(512)
    offsets = rng.uniform([-12, -10, -11, -17, -9, 0], [12, 10, 11, 17, 9, 0], (10, 6))
    return np.deg2rad(np.asarray(HOME_DEG) + offsets)


def _true_gravity(model, poses):
    """Judge by differentiating the hidden plant's potential energy at rest."""
    import mujoco
    from robot_controllers.bench.fivebar import closed_qpos

    data = mujoco.MjData(model)

    def potential(q):
        data.qpos[:] = closed_qpos(q)
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_energyPos(model, data)
        return float(data.energy[0])

    step = 1e-5  # radians
    return np.asarray([
        [(potential(angles + delta) - potential(angles - delta)) / (2 * step)
         for delta in step * np.eye(len(JOINTS))]
        for angles in poses
    ])


def _relative_errors(rd, masses, poses, truth):
    values = np.array([masses[link] for link in LINKS])
    predicted = np.array([fixed + per_kg @ values for fixed, per_kg in map(rd.gravity_terms, poses)])
    assert np.isfinite(predicted).all() and np.min(np.linalg.norm(truth, axis=1)) > 1.0
    return np.linalg.norm(predicted - truth, axis=1) / np.linalg.norm(truth, axis=1)


def _run(world, plan):
    from robot_msgs.control import run_sequence

    with open_twin("fivebar", world) as hw:
        run = run_sequence(hw, plan)
    assert run.status == "done", run.result.reason
    assert any(state.truth is not None for state in run.states)
    return replace(run, states=[state.replace(truth=None) for state in run.states])


@twin
@pytest.mark.parametrize("factors", [(1.27, 0.77, 1.29), (0.81, 1.32, 0.74)], ids=["light-forearm", "heavy-forearm"])
def test_dithered_fit_recovers_gravity_in_ten_unseen_poses(monkeypatch, factors):
    from robot_models.results import MassParameters
    from robot_skills.skills.system_id.mass_id import identify_masses, mass_id_sequence

    rd, config = _fivebar_copy()
    plan = mass_id_sequence(rd, config, TRAINING)
    world, model = _hidden_fivebar(monkeypatch, factors)
    run = _run(world, plan)
    estimate = identify_masses(rd, (run,))
    assert isinstance(estimate, MassParameters) and estimate.ok, estimate
    assert not set(estimate.missing).intersection(LINKS)
    assert all(math.isfinite(estimate.masses_kg[link]) and estimate.masses_kg[link] > 0 for link in LINKS)
    poses = _score_poses()
    truth = _true_gravity(model, poses)
    nominal = _relative_errors(rd, rd.nominal_masses_kg, poses, truth)
    errors = _relative_errors(rd, estimate.masses_kg, poses, truth)
    print("Measured held-out gravity errors (%):", np.round(errors * 100, 4).tolist())
    assert max(nominal) > GATE, "hidden mass changes must break the nominal predictor"
    assert len(errors) == 10 and max(errors) <= GATE


def _static_plan(rd):
    from robot_msgs.control import JointCommand, JointCommandSequence
    from robot_msgs.control.primitives import Command, Delay

    masses = np.array(list(rd.nominal_masses_kg.values()))
    backoff = np.deg2rad([1.6, 2.0, 1.7, 2.0, 1.7, 0.0])

    def move(target, speed):
        fixed, per_kg = rd.gravity_terms(target)
        effort = fixed + per_kg @ masses
        return Command(tuple(
            JointCommand.to(joint, float(angle), speed=speed, max_effort=cap,
                            stiffness=kp, damping=kd, feedforward_effort=float(ff))
            for joint, angle, cap, kp, kd, ff in zip(
                JOINTS, target, CAPS_NM, (50, 80, 80, 25, 25, 25), (3, 5, 5, 1, 1, 1), effort, strict=True
            )
        ))

    steps = []
    for index, target in enumerate(map(np.asarray, TRAINING)):
        # Same training centers, but each rest follows only a positive final approach.
        steps.extend((move(target - backoff, 0.45), Delay(1.2), move(target, 0.055),
                      Delay(2.0, name=f"static hold {index}")))
    return JointCommandSequence(name="no-dither mass mutation", joint_names=JOINTS, steps=tuple(steps))


@twin
def test_holds_without_dither_leave_a_gravity_bias(monkeypatch):
    from robot_models.results import MassParameters
    from robot_skills.skills.system_id.mass_id import identify_masses

    rd, _ = _fivebar_copy()
    world, model = _hidden_fivebar(monkeypatch, (1.27, 0.77, 1.29))
    run = _run(world, _static_plan(rd))
    windows = [begin for begin, label in run.steps if label.startswith("static hold ")]
    assert len(windows) == len(TRAINING)
    rows = [state for begin in windows for state in run.states
            if begin + 1.6 < state.header.stamp < begin + 1.96]
    assert len(rows) >= len(TRAINING) and max(np.max(np.abs(row.velocity)) for row in rows) < 0.01
    # Independent diagnostic: fit the same nominal columns literally to static
    # efforts. The test still proves bias when the skill refuses these records.
    terms = [rd.gravity_terms(row.position) for row in rows]
    design = np.concatenate([per_kg for _, per_kg in terms])
    observed = np.concatenate([row.effort - fixed for row, (fixed, _) in zip(rows, terms, strict=True)])
    masses = np.linalg.lstsq(design, observed, rcond=None)[0]
    poses = _score_poses()
    truth = _true_gravity(model, poses)
    errors = _relative_errors(rd, dict(zip(LINKS, masses, strict=True)), poses, truth)
    print("No-dither held-out gravity errors (%):", np.round(errors * 100, 4).tolist())
    assert max(errors) > GATE
    mutant = identify_masses(rd, (run,))
    assert isinstance(mutant, MassParameters)
    if mutant.ok:
        assert max(_relative_errors(rd, mutant.masses_kg, poses, truth)) > GATE
