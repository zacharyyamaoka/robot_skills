"""The bam_fb_v2 twin with a SEALED actuator truth, and the wizard ticked on it with the real leaves (CalibrateKt / CalibrateFriction /
CalibrateAll, 2026-12-02). A ruler file: written before the leaves, never edited to make them pass.

What is hidden (only this file and the tests that import it see it; the leaves get a robot copy and a run(plan) callable):
- a per-drive torque-constant scale (true torque / the torque the board reports and commands): every torque term a command carries
  (stiffness, damping, feedforward, cap) reaches the joint times the scale, and the board reports its own number, the joint's / scale
  (`KtScaled`, exact for the board's PD law, which is linear in all four);
- friction moved off today's constants: Coulomb Fc0 that grows with the torque the drive transmits (Fc = Fc0 + Kl |tau|, BAM's M3), a
  static level above it (Stribeck, falling to the sliding level within ~2 stribeck_rad_s) and net viscous damping. MuJoCo's frictionloss
  is set every physics step from the drive's own torque (the static level at that load), and a passive force gives the sliding motion
  back the static excess (`_friction_hook`, one 0.25 ms step behind the torque);
- the measured masses (sim2real.masses, the 15c file) on the plant, while the leaves' description keeps the CAD masses.

The leaves never import this file and never read the truth: `TwinCell.run` strips each state's GroundTruth before handing it back.

Runs with the device-free twin runtime (tests/twins.py): bam_rack_twin's venv, the sim2real tree on the path.
"""

from __future__ import annotations

import functools
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

JOINTS = ("revolute_3", "revolute_6", "revolute_7", "revolute_11", "revolute_14", "revolute_17")
ROLE = dict(zip(JOINTS, ("j1", "j2", "c1", "w1", "w2", "w3"), strict=True))
REPO = Path(__file__).resolve().parents[1] / "src" / "robot_skills"

# ready_to_pick (the config's NamedPose) and the gravity-calibration study's variants (zach_brain reports/
# gravity-calibration-ideas-bam-fb-v2-2026-12-02.py): the claw weight's torque per drive is the Kt signal
READY = (-0.0349, 1.1666, 1.835, 1.0282, 1.5708, 0.0)
KT_POSES = (READY, (-0.0349, 1.1666, 1.835, 0.0, 1.5708, 0.0), (-0.0349, 1.0466, 1.935, 1.0282, 1.5708, 0.0))
KT_CHECK_POSES = ((-0.0349, 1.2466, 1.755, 0.6, 1.5708, 0.0),)
# friction sweep candidates: the plan picks, per drive, the two that load it most differently (Kl needs two loads)
FRICTION_POSES = (READY, (0.0, 0.329, 0.714, 0.482, 1.5708, 0.0), (0.0, 1.5, 2.4, 1.2, 1.5708, 0.0), (0.0, 0.75, 1.3, 0.7, 1.5708, 0.0))
# today's constants (what the arm runs): J2 / C1 Coulomb 0.70 / 0.78 N.m (sim2real docs/CALIBRATE.md, "a bench constant, never refit on
# bam_fb_v2"), the rest and every viscous term the twin's FivebarTruth defaults
TODAY = {
    "revolute_3": {"coulomb_nm": 0.70, "viscous_nm_s_rad": 0.08},
    "revolute_6": {"coulomb_nm": 0.70, "viscous_nm_s_rad": 0.14375},
    "revolute_7": {"coulomb_nm": 0.78, "viscous_nm_s_rad": 0.140625},
    "revolute_11": {"coulomb_nm": 0.0413, "viscous_nm_s_rad": 0.0},
    "revolute_14": {"coulomb_nm": 0.065646, "viscous_nm_s_rad": 0.000448},
    "revolute_17": {"coulomb_nm": 0.061131, "viscous_nm_s_rad": 0.0},
}
CLAMP_GRAMS = 500.0


@dataclass(frozen=True)
class ActuatorTruth:
    """Per drive, in JOINTS order. Torques in TRUE N.m (the joint's)."""
    kt_scale: tuple[float, ...]
    coulomb0_nm: tuple[float, ...]
    load_coeff: tuple[float, ...]
    static_extra_nm: tuple[float, ...]
    viscous_nm_s_rad: tuple[float, ...]
    stribeck_rad_s: float = 0.02

    def board(self, joint: str) -> dict[str, float]:
        """What a fit on the board's torque must find for `joint`: true values divided by the scale (Kl is scale-free)."""
        j = JOINTS.index(joint)
        s = self.kt_scale[j]
        return {"kt_scale": s, "coulomb_nm": self.coulomb0_nm[j] / s, "load_coeff": self.load_coeff[j],
                "static_nm": (self.coulomb0_nm[j] + self.static_extra_nm[j]) / s, "viscous_nm_s_rad": self.viscous_nm_s_rad[j] / s}


# The sealed truth. Kt off by 8-12 % on the drives a claw weight loads (J2, C1, W1); J2 / C1 Coulomb 30-40 % off today's 0.70 / 0.78.
SEALED = ActuatorTruth(
    kt_scale=(0.93, 1.11, 0.88, 1.09, 0.95, 1.04),
    coulomb0_nm=(0.60, 0.50, 1.05, 0.06, 0.08, 0.05),
    load_coeff=(0.05, 0.08, 0.07, 0.04, 0.04, 0.04),
    static_extra_nm=(0.18, 0.15, 0.30, 0.02, 0.02, 0.02),
    viscous_nm_s_rad=(0.10, 0.25, 0.22, 0.004, 0.004, 0.003),
)


# ------------------------------------------------------------------------------------------------ the plant with the truth in it


class _FrictionHook:
    """mjcb_passive: Fc0 + Kl |tau| + static excess as the drive's frictionloss (MuJoCo's dry friction holds up to it at rest), and the
    static excess handed back while sliding (net Stribeck: static at rest, Fc0 + Kl |tau| once moving). Only on models whose drives carry
    frictionloss (the plant; the controller's nominal copies have none)."""

    def __init__(self, truth: ActuatorTruth):
        self.truth = truth
        self.errors: list[str] = []
        self._dofs: dict[int, np.ndarray] = {}

    def __call__(self, model, data) -> None:
        try:
            key = model.nv
            if key not in self._dofs:
                self._dofs[key] = np.array([model.jnt_dofadr[model.joint(name).id] for name in JOINTS])
            dofs = self._dofs[key]
            if not np.all(model.dof_frictionloss[dofs] > 0.0):
                return
            truth = self.truth
            tau = np.abs(data.qfrc_applied[dofs])
            static = np.asarray(truth.static_extra_nm)
            model.dof_frictionloss[dofs] = np.asarray(truth.coulomb0_nm) + np.asarray(truth.load_coeff) * tau + static
            v = data.qvel[dofs]
            data.qfrc_passive[dofs] += static * (1.0 - np.exp(-(v / truth.stribeck_rad_s) ** 2)) * np.sign(v)
        except Exception as error:  # noqa: BLE001 - an exception in a MuJoCo callback aborts the process: keep it and raise after
            self.errors.append(repr(error))


class KtScaled:
    """A HardwareInterface whose drives have a torque-constant error: the joint gets scale x every torque term the board is commanded,
    and the board reports the joint's torque / scale. GroundTruth is stripped from every state (sealed)."""

    def __init__(self, hw, scale: Mapping[str, float]):
        self.hw, self.scale = hw, dict(scale)
        self.joint_names, self.period_s, self.simulated = hw.joint_names, hw.period_s, True

    def _scales(self, names) -> np.ndarray:
        return np.array([self.scale.get(name, 1.0) for name in names])

    def write(self, command, defines=None):
        s = self._scales(command.name)

        def scaled(name):
            value = getattr(command, name)
            if value is None:
                return None
            value = np.asarray(value, float)
            if name in ("stiffness", "damping") and np.any(np.isnan(value) & (np.asarray(command.mode or ("position",) * len(s)) == "position")):
                raise AssertionError("a position command left a gain to the board's default: the truth cannot scale it")
            return value * s

        self.hw.write(command.replace(**{name: scaled(name) for name in ("stiffness", "damping", "feedforward_effort", "max_effort")}),
                      defines)

    def read(self):
        state = self.hw.read()
        return state.replace(effort=None if state.effort is None else np.asarray(state.effort, float) / self._scales(state.name), truth=None)


def calibration_description():
    """(rd, config): the CAD prior the leaves get. test_mass_id's five-bar copy (gravity_terms, nominal_masses_kg: the CAD masses) with
    the first-moment seam (fivebar_gravity_regressor: gravity_parameters, gravity_regressor - CAD priors, reached through __getattr__)
    plus self_weigh's tool_position seam and the boards' torque caps as the joint limits' max_effort (the CAD's 24.25 N.m is the motor's,
    not what the boards allow)."""
    from robot_controllers.bench import fivebar
    from robot_msgs.trajectory import JointLimits

    from fivebar_gravity_regressor import fivebar_description

    mass_rd, config = fivebar_description()
    cad = mass_rd.description.joint_limits().select(JOINTS)
    limits = JointLimits(joint_names=JOINTS, min_position=cad.min_position, max_position=cad.max_position,
                         max_velocity=np.minimum(cad.max_velocity, 2.0), max_effort=fivebar.FIVEBAR_TRUTH.torque_cap_nm)

    @dataclass(frozen=True)
    class CalibrationDescription:
        """The leaves' description: the mass seam, tool_position (joint name -> rad), the boards' caps."""
        inner: Any

        def __getattr__(self, name):
            return getattr(self.inner, name)

        @property
        def nominal_masses_kg(self):
            return self.inner.nominal_masses_kg

        @property
        def mass_joint_names(self):
            return JOINTS

        def gravity_terms(self, positions):
            return self.inner.gravity_terms(positions)

        def joint_limits(self):
            return limits

        def tool_position(self, joint_positions):
            q = np.array([float(joint_positions[name]) for name in JOINTS])
            return fivebar.tool_position(q)

    return CalibrationDescription(mass_rd), config


def _hidden_plant_models(monkeypatch, truth: ActuatorTruth):
    """The plant's MuJoCo model with the measured masses and the truth's friction levels; the claw payload is the cell's."""
    import mujoco
    from robot_controllers.bench import fivebar
    from sim2real import masses

    original = fivebar._plant_model.__wrapped__

    @functools.lru_cache(maxsize=4)
    def hidden(payload_kg, plant_truth):
        model = original(payload_kg, plant_truth)
        masses.apply(model)
        mujoco.mj_setConst(model, mujoco.MjData(model))
        return model

    monkeypatch.setattr(fivebar, "_plant_model", hidden)
    return fivebar.FivebarTruth(coulomb_nm=tuple(np.add(truth.coulomb0_nm, truth.static_extra_nm)),
                                viscous_nm_s_rad=tuple(truth.viscous_nm_s_rad))


class TwinCell:
    """The simulated cell behind CalibrationRig.run: each plan plays on a fresh twin session that starts where the last one ended, with
    the claw's current payload (what the scripted operator clamped). Its clock is simulated: runs and waits move it, nothing sleeps."""

    def __init__(self, monkeypatch, truth: ActuatorTruth = SEALED):
        """`monkeypatch`: a pytest MonkeyPatch kept open for as long as the cell runs plans."""
        from test_mass_id import JOINTS as MASS_JOINTS

        assert MASS_JOINTS == JOINTS
        self.truth = truth
        self.rd, self.config = calibration_description()
        self.plant_truth = _hidden_plant_models(monkeypatch, truth)
        self.hook = _FrictionHook(truth)
        self.payload_kg = 0.0
        self.pose = dict(zip(JOINTS, READY, strict=True))
        self.now_s = 0.0
        self.runs: list[Any] = []

    def set_payload(self, kg: float) -> None:
        self.payload_kg = float(kg)

    def clock_s(self) -> float:
        return self.now_s

    def wait_s(self, seconds: float) -> None:
        self.now_s += float(seconds)

    def run(self, plan):
        import mujoco
        from robot_msgs.control import HardwareInterface, run_sequence
        from sim2real import hardware
        from sim2real.hardware.fivebar_twin import FivebarWorld

        world = FivebarWorld(truth=self.plant_truth, payload_kg=self.payload_kg,
                             start_q={ROLE[name]: angle for name, angle in self.pose.items()})
        hw = HardwareInterface.from_robot_description(self.rd.description, hardware.FivebarTwinConfig(world), config=self.config)
        mujoco.set_mjcb_passive(self.hook)
        try:
            run = run_sequence(KtScaled(hw, dict(zip(JOINTS, self.truth.kt_scale, strict=True))), plan)
        finally:
            mujoco.set_mjcb_passive(None)
            hw.close()
        assert not self.hook.errors, self.hook.errors
        assert all(state.truth is None for state in run.states), "the truth must never reach a leaf"
        last = run.states[-1]
        self.pose = {name: float(last.position[last.name.index(name)]) for name in JOINTS}
        self.now_s += float(last.header.stamp - run.states[0].header.stamp)
        self.runs.append(run)
        return run


# ------------------------------------------------------------------------------------------------ the wizard, ticked and recorded


@dataclass
class WizardRun:
    """One tree run with the real leaves: the root answer per tick, the clock it ticked at, what each leaf node answered and wrote."""
    tree: str
    initial: dict
    blackboard: dict
    statuses: list
    times: list
    leaf_log: list  # (tick, path, "tick" | "halt", status, {output port: value})
    leaf_ids: dict
    cell: Any
    operator: Any
    wall_s: float
    calibration_dir: Path


class _Recorder:
    """A leaf node's module, recording each answer and the outputs it returned, then passing them on unchanged."""

    def __init__(self, module, path: str, log: list, controller):
        self._module, self._path, self._log, self._controller = module, path, log, controller
        if hasattr(module, "halt"):
            self.halt = self._halt
        if getattr(module, "REACTIVE", False) is True:
            self.REACTIVE = True

    def __getattr__(self, name):
        return getattr(self._module, name)

    def tick(self, blackboard, params):
        result = self._module.tick(blackboard, params)
        status, outputs = (result if isinstance(result, tuple) else (result, {}))
        self._log.append((self._controller.tick_no, self._path, "tick", status, dict(outputs or {})))
        return result

    def _halt(self, blackboard, params):
        self._log.append((self._controller.tick_no, self._path, "halt", "IDLE", {}))
        return self._module.halt(blackboard, params)


def scenario_rules(name: str, cell: TwinCell):
    """The scripted operator for each operator path: who answers what, after how long, and what their hands do."""
    from robot_skills.skills.operator import OperatorRule

    clamp = OperatorRule(match="clamp", answer=f"{CLAMP_GRAMS:g}", after_s=40.0, act=lambda: cell.set_payload(CLAMP_GRAMS / 1000.0))
    remove = OperatorRule(match="remove", answer="", after_s=25.0, act=lambda: cell.set_payload(0.0))
    if name == "answered":
        return (clamp, remove)
    if name == "never_answered":
        return (OperatorRule(match="clamp", answer=None),)
    if name == "remove_unanswered":
        return (clamp, OperatorRule(match="remove", answer=None))
    raise KeyError(name)


#: per scenario: the drives the friction routine sweeps (the operator paths sweep J2 only, to keep the suite minutes, not tens of minutes)
#: and how many of test_mass_id's eight training poses IdentifyMasses plays (all: fewer leave a mass unobservable)
SCENARIOS = {
    "answered": {"friction_drives": "revolute_6,revolute_7,revolute_11", "mass_poses": 8},
    "never_answered": {"friction_drives": "revolute_6", "mass_poses": 8},
    "remove_unanswered": {"friction_drives": "revolute_6", "mass_poses": 8},
}
_RUNS: dict[str, WizardRun] = {}


def run_wizard(name: str, tmp_root: Path, *, poll_s: float = 1.0, max_ticks: int = 5000) -> WizardRun:
    """CalibrateAll on the twin with the real leaves, once per scenario per session (cached). `poll_s`: how far the simulated clock moves
    between two ticks while a leaf is RUNNING (the operator's wait)."""
    if name in _RUNS:
        return _RUNS[name]
    import pytest

    with pytest.MonkeyPatch.context() as monkeypatch:
        _RUNS[name] = _run_wizard(name, monkeypatch, tmp_root, poll_s, max_ticks)
    return _RUNS[name]


def _run_wizard(name, monkeypatch, tmp_root, poll_s, max_ticks) -> WizardRun:
    from robot_behaviour_tree.cpp_controller import tree_controller
    from robot_msgs.robot import RobotCopy
    from robot_skills.skills.calibrate.rig import CalibrationRig
    from robot_skills.skills.operator import ScriptedOperator
    from test_mass_id import TRAINING

    cell = TwinCell(monkeypatch)
    operator = ScriptedOperator(scenario_rules(name, cell))
    rig = CalibrationRig(robot_copy=RobotCopy(cell.rd, cell.config, None), run=cell.run, operator=operator, clock=cell.clock_s,
                         wait=cell.wait_s)
    folder = tmp_root / name
    folder.mkdir(parents=True, exist_ok=True)
    options = SCENARIOS[name]
    initial = {
        "calibration_dir": str(folder),
        "kt_poses": [list(pose) for pose in KT_POSES],
        "kt_check_poses": [list(pose) for pose in KT_CHECK_POSES],
        "friction_poses": [list(pose) for pose in FRICTION_POSES],
        "friction_drives": options["friction_drives"],
        "friction_prior": TODAY,
        "poses": [list(pose) for pose in TRAINING[: options["mass_poses"]]],
        "payload_unknown": False,
        # no earlier results, no reason yet: plain values both tree engines hold alike (a key never written reads as no value)
        "kt_result": "",
        "friction_result": "",
        "why": "",
    }
    controller = tree_controller(REPO, "CalibrateAll", engine="python", robot=rig, blackboard=dict(initial))
    log: list = []
    leaf_ids: dict = {}

    def bind(node):
        if node.leaf is not None:
            leaf_ids[node.path] = node.leaf.id
            node.leaf = replace(node.leaf, module=_Recorder(node.leaf.module, node.path, log, controller))
        for child in node.children:
            bind(child)

    bind(controller.simulator.root)
    statuses, times = [], []
    started = time.monotonic()
    for _ in range(max_ticks):
        times.append(cell.clock_s())
        status = controller.tick_once()
        statuses.append(status)
        if status != "RUNNING":
            break
        cell.wait_s(poll_s)
    else:
        raise AssertionError(f"CalibrateAll still RUNNING after {max_ticks} ticks")
    return WizardRun(tree="CalibrateAll", initial=initial, blackboard=dict(controller.blackboard), statuses=statuses, times=times,
                     leaf_log=log, leaf_ids=leaf_ids, cell=cell, operator=operator, wall_s=time.monotonic() - started,
                     calibration_dir=folder)


def files_under(folder: Path) -> list[Path]:
    return sorted(path for path in Path(folder).rglob("*") if path.is_file())
