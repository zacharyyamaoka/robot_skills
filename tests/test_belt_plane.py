"""C8 belt probe acceptance. All motion is device-free.

Run with:

    CAPMIG_DEPENDENCIES=/home/bam/worktrees/capmig/verification/wave3-c8 bash /tmp/capmig-run-lane /home/bam/worktrees/capmig/C8 robot_skills tests/test_belt_plane.py

The public grid is a 4×4 set of (x, y) metres in the arm base. A nominal
description supplies inverse kinematics for the calibrated probe point and
forward kinematics from named encoder positions. The closed-chain copy also
supplies nominal gravity compensation in joint order, so the low-speed
position loop does not drop the jaw below the belt edge before the approach.
The skill receives no belt truth. The same plan probes two stock contact twins
with different hidden heights and two-axis tilts. At every recorded touch,
the fixed jaw must actually touch the belt. A three-point line must be refused
by name.
"""

from __future__ import annotations

from dataclasses import replace
from importlib.util import find_spec
from itertools import product
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from purity import names_in
from robot_models.results import BeltPlane
from robot_msgs.control import (
    JointCommandController,
    JointCommandResult,
    JointCommandSequence,
    JointTable,
    Servo,
    ServoState,
    run_sequence,
)
from robot_msgs.control.primitives import Condition, EffortStall, InCollision, Record, Stall
from robot_msgs.control.run import SequenceRun
from robot_msgs.manipulation import NamedPose
from robot_msgs.robot import RobotConfig
from robot_msgs.shape import Plane
from robot_msgs.std import Header
from robot_msgs.trajectory import JointLimits


GRID = tuple(product((0.175, 0.195, 0.215, 0.235), (-0.065, -0.065 / 3, 0.065 / 3, 0.065)))
LINE = tuple((x, 0.0) for x in (0.175, 0.195, 0.235))
BASE_FRAME = "base_link"
APPROACH_Z_M = 0.112
TARGET_Z_M = 0.062
PROBE_GUARDS = (InCollision, EffortStall, Stall)


def _probe_settings(names):
    return {
        "approach_z_m": APPROACH_Z_M,
        "target_z_m": TARGET_Z_M,
        "approach_speed_rad_s": 0.18,
        "descent_speed_rad_s": 0.05,
        "contact_timeout_s": 6.0,
        "contact_joint": names[1],
    }


def _probe_home(names, positions):
    return NamedPose(name="probe_home", group="arm", joint_names=names, positions=positions)


def _analytical_copy():
    names = ("x_slide", "y_slide", "z_slide")
    limits = JointLimits(
        joint_names=names, min_position=(-1.0,) * 3, max_position=(1.0,) * 3,
        max_velocity=(0.5,) * 3, max_effort=(8.0,) * 3,
    )
    rd = SimpleNamespace(
        frame_id=BASE_FRAME,
        joint_names=names,
        belt_probe=_probe_settings(names),
        joint_limits=lambda: limits,
        tool_position=lambda joints: np.array([joints[name] for name in names]),
        inverse_kinematics=lambda point, seed=None: dict(zip(names, point, strict=True)),
        gravity_effort=lambda _joints: dict.fromkeys(names, 0.0),
    )
    config = RobotConfig.for_hardware(
        "cartesian fixture", JointTable(joints={name: Servo(can_id=i) for i, name in enumerate(names, 1)}),
        probe_home=_probe_home(names, (0.2, 0.0, APPROACH_Z_M)),
    )
    return rd, config


def acceptance_plan():
    """Build the nominal pure plan for the dispatcher's separate-process comparison."""
    from robot_skills.skills.calibrate.belt_plane import belt_plane_sequence

    rd, config = _analytical_copy()
    return belt_plane_sequence(rd, config, GRID), rd


def _contact_phases(plan):
    return tuple(
        step for step in plan.primitives
        if isinstance(step, Condition) and any(isinstance(predicate, PROBE_GUARDS) for predicate in step.until)
    )


def _records(phase):
    return (phase.record,) if isinstance(phase.record, Record) else tuple(phase.record or ())


def _assert_guarded(plan, grid):
    assert isinstance(plan, JointCommandSequence)
    phases = _contact_phases(plan)
    assert len(phases) == len(grid), "each grid descent needs its own stock contact condition"
    for phase in phases:
        assert phase.timeout is not None, "a descent needs a bounded no-contact outcome"
        assert any(record.channel == "position" for record in _records(phase)), "record the contact tick"
    return phases


def test_belt_probe_is_a_pure_deterministic_joint_plan():
    from robot_skills.skills.calibrate import belt_plane

    assert names_in(Path(belt_plane.__file__).read_text(encoding="utf-8")) == ([], [])
    first, _ = acceptance_plan()
    second, _ = acceptance_plan()
    _assert_guarded(first, GRID)
    assert json.dumps(first.to_dict(), sort_keys=True) == json.dumps(second.to_dict(), sort_keys=True)


def test_three_collinear_contacts_are_refused_by_name():
    from robot_skills.skills.calibrate.belt_plane import belt_plane_sequence, identify_belt_plane

    rd, config = _analytical_copy()
    try:
        plan = belt_plane_sequence(rd, config, LINE)
    except ValueError as exc:
        assert "collinear" in str(exc).lower(), str(exc)
        return

    # Give the fitter three exact samples on the requested line. Using encoder
    # noise to make the point matrix nominally full rank would hide the mutation.
    phases = _assert_guarded(plan, LINE)
    states, recorded = [], {}
    for stamp, ((x, y), phase) in enumerate(zip(LINE, phases, strict=True), 1):
        position = (x, y, 0.083)
        states.append(ServoState(name=rd.joint_names, position=position, header=Header(stamp=stamp)))
        readings = dict(zip(rd.joint_names, position, strict=True))
        for request in _records(phase):
            if request.channel == "position":
                recorded.setdefault(request.tag, []).append(
                    (stamp, request.joint, request.channel, readings[request.joint])
                )
    run = SequenceRun(name=plan.name, status="done", result=JointCommandResult(status="done", records=recorded), states=states)
    try:
        result = identify_belt_plane(rd, (run,))
    except ValueError as exc:
        assert "collinear" in str(exc).lower(), str(exc)
        return
    assert isinstance(result, BeltPlane)
    assert not result.ok and result.plane is None, result
    assert "collinear" in result.detail.lower(), result.detail


twin = pytest.mark.skipif(
    any(find_spec(package) is None for package in ("mujoco", "scipy", "sim2real", "robot_controllers")),
    reason="full-arm contact simulation requires the stock rack twin test runtime",
)


class _FullArmProbe:
    """Independent nominal CAD FK and point IK on the stock working assembly."""

    frame_id = BASE_FRAME
    home = (-0.035, 1.1666, 1.8350, 1.20, 1.40, 0.18, 0.05)

    def __init__(self):
        from robot_controllers.bench.fivebar import _Chain
        from sim2real.sim.homing import fullarm_plant as stock

        self.joint_names = stock.JOINTS
        self.belt_probe = _probe_settings(self.joint_names)
        self._model = stock.build_rig().model
        self._chain = _Chain(self._model)
        self._tip = self._model.geom("prim_hard_stop_3_1").id
        self._claw = int(self._model.joint(stock.CLAW).qposadr[0])
        self._ranges = np.array([self._model.jnt_range[self._model.joint(name).id] for name in self.joint_names])
        self._orientation = self._point_and_orientation(np.array(self.home))[1]

    def joint_limits(self):
        return JointLimits(
            joint_names=self.joint_names, min_position=self._ranges[:, 0], max_position=self._ranges[:, 1],
            max_velocity=(0.5,) * len(self.joint_names), max_effort=(7.0, 10.0, 10.0, 1.15, 1.15, 1.15, 0.35),
        )

    def _point_and_orientation(self, angles):
        self._chain.qpos0[self._claw] = angles[-1]
        self._chain.close(angles[:-1])
        data = self._chain.data
        orientation = data.geom_xmat[self._tip].reshape(3, 3).copy()
        # The probe is the lower corner of the stock fixed-jaw box. Approach
        # orientation keeps that vertex lowest across the two small belt tilts.
        corner = np.sign(-orientation[2]) * self._model.geom_size[self._tip]
        return data.geom_xpos[self._tip] + orientation @ corner, orientation

    def tool_position(self, joints):
        """Calibrated fixed-jaw probe point in metres from measured named joints."""
        return self._point_and_orientation(np.array([joints[name] for name in self.joint_names]))[0]

    def gravity_effort(self, joints):
        """Nominal support torques in N·m by joint, projected onto the closed chain."""
        import mujoco

        self.tool_position(joints)
        data = self._chain.data
        mujoco.mj_forward(self._model, data)
        arm = self._chain.selection().T @ data.qfrc_bias
        return dict(zip(self.joint_names, (*arm, data.qfrc_bias[self._claw]), strict=True))

    def inverse_kinematics(self, point, seed=None):
        """Solve the calibrated probe point on the nominal CAD working branch."""
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation

        def residual(drives):
            position, orientation = self._point_and_orientation(np.r_[drives, self.home[-1]])
            return np.r_[position - point, 0.1 * Rotation.from_matrix(self._orientation.T @ orientation).as_rotvec()]

        initial = self.home[:-1] if seed is None else [seed[name] for name in self.joint_names[:-1]]
        solution = least_squares(residual, initial, xtol=3e-12, ftol=3e-12, gtol=3e-12)
        if np.linalg.norm(solution.fun) > 1e-7:
            raise ValueError(f"the fixed-jaw probe cannot reach {tuple(point)}")
        return dict(zip(self.joint_names, (*solution.x, self.home[-1]), strict=True))


class _FixedJawContact:
    """The stock world's physically-false/true contact signal for InCollision."""

    def __init__(self, plant, belt_name):
        self.plant = plant
        self.pair = f"{belt_name}/hard_stop_3"
        self.times = set()

    def observe(self, state):
        if self.pair in self.plant.belt_contacts():
            self.times.add(state.header.stamp)

    def contact(self, state, _command, _time):
        self.observe(state)
        return dict.fromkeys(state.name, state.header.stamp in self.times)


def _measure(plan, rd, belt_top_m, tilt_deg):
    from sim2real.hardware import FullArmContactWorld
    from sim2real.sim.homing import fullarm_plant as stock
    from twins import open_twin

    j1, j2, c1, w1, w2, w3, claw = np.degrees(rd.home)
    # Stock CAD-to-Craig offsets, with the working knee selected.
    start = stock.ArmStart("probe home", j2 + 90.0, c1 + 137.45861811322,
                           (w1, w2, w3), claw, knee=-1, j1_deg=j1)
    world = FullArmContactWorld(
        start=start, belt_top_m=belt_top_m, belt_tilt_rad=tuple(np.radians(tilt_deg)),
        start_held=True, settle_s=0.0, cogging=False, encoder_offset=dict.fromkeys(rd.joint_names, 0.0),
    )
    with open_twin("fullarm_contact", world) as hw:
        truth = hw.backend.belt_plane()
        contacts = _FixedJawContact(hw.backend.plant, stock.BELT)
        controller = JointCommandController(hw.joint_names, detector=contacts)
        run = run_sequence(hw, plan, controller=controller, on_tick=lambda _tick, state: contacts.observe(state))
    assert run.result is not None
    assert run.status == "done" and run.result.status == "done", (run.status, run.result.reason)
    ticks = {
        stamp for group in run.result.records.values() for stamp, _joint, channel, _value in group
        if channel == "position"
    }
    assert len(ticks) == len(GRID), "each descent must produce one observable contact sample"
    assert ticks <= contacts.times, "a recorded contact must be a physical fixed-jaw contact"
    # The detector sees only a physical yes/no in the controller. The fitter
    # receives measured encoders and controller records, with the truth removed.
    return replace(run, states=[state.replace(truth=None) for state in run.states]), truth


def _plane_error(plane, truth):
    def z_on(surface):
        return np.array([-(surface.d + surface.a * x + surface.b * y) / surface.c for x, y in GRID])

    def tilt_of(surface):
        return np.degrees(np.arctan(surface.coef[:2] / surface.c))

    return float(np.max(np.abs(z_on(plane) - z_on(truth))) * 1000), np.abs(tilt_of(plane) - tilt_of(truth))


@twin
def test_same_guarded_plan_recovers_two_hidden_belt_planes():
    from robot_skills.skills.calibrate.belt_plane import belt_plane_sequence, identify_belt_plane
    from twins import copy_for

    rd = _FullArmProbe()
    _description, nominal = copy_for("fullarm_contact")
    config = RobotConfig.for_hardware(nominal.name, nominal.joints, probe_home=_probe_home(rd.joint_names, rd.home))
    plan = belt_plane_sequence(rd, config, GRID)
    _assert_guarded(plan, GRID)
    for belt_top_m, tilt_deg in ((0.082, (0.65, -0.60)), (0.087, (-0.75, 0.90))):
        run, truth = _measure(plan, rd, belt_top_m, tilt_deg)
        result = identify_belt_plane(rd, (run,))
        assert isinstance(result, BeltPlane)
        assert result.ok and isinstance(result.plane, Plane), result
        assert result.frame_id == BASE_FRAME
        height_mm, tilt_errors_deg = _plane_error(result.plane, truth)
        print(f"Hidden belt {belt_top_m * 1000:.1f} mm, {len(GRID)} physical touches: "
              f"max on-grid height error {height_mm:.4f} mm; "
              f"tilt errors {tilt_errors_deg[0]:.5f}°, {tilt_errors_deg[1]:.5f}°")
        assert height_mm <= 0.5
        assert np.max(tilt_errors_deg) <= 0.1
