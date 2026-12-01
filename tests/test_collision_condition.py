"""D1: a stock InCollision guard stops a UR5e twin at an unannounced wall.

    BAM_LANE_NO_DEVICES=1 CAPMIG_DEPENDENCIES=/home/bam/worktrees/capmig/verification/wave3-base bash /tmp/capmig-run-lane /home/bam/worktrees/capmig/D1 robot_skills tests/test_collision_condition.py

Held: one named stock guard per requested joint, reproducible bytes, at most 40 ms
from MuJoCo's first physical contact to the abort tick, and ten clean seeded
moves without a false alarm. The stock JTC monitor is a test detector behind
JointCommandController's protocol. It sees measured state and prior command.
The wall location, contact time and contact force stay with the physics oracle.
Removing the guards from the same plan must fail the physical timing gate.
"""

from __future__ import annotations

import importlib.util
import math
from collections.abc import Mapping
from pathlib import Path
from random import Random

import numpy as np
import pytest

from purity import names_in
from twins import copy_for, open_twin


twin = pytest.mark.skipif(
    any(importlib.util.find_spec(module) is None
        for module in ("mujoco", "robot_controllers", "robot_diagnostics")),
    reason="UR5e contact proof needs the twin and stock JTC monitor",
)
PAN = "shoulder_pan_joint"
COLLISION_SEEDS = (712, 725)
MAX_LATENCY_S = 0.040


def acceptance_plan():
    from robot_msgs.control import JointCommandSequence
    from robot_msgs.control.primitives import Condition, Elapsed
    from robot_skills.skills.conditions.collision import collision_guard

    description, config = copy_for("ur5e")
    joints = config.joints.names
    guards = collision_guard(description, config, joints)
    return JointCommandSequence(joint_names=joints, steps=(Condition((Elapsed(duration=1),), fail=guards),)), description


def test_guard_uses_stock_failures_and_settings_are_reproducible():
    from robot_msgs.control.primitives import FailWhen, InCollision
    from robot_skills.skills.conditions import collision

    assert names_in(Path(collision.__file__).read_text()) == ([], [])
    for model in ("ur5e", "fivebar"):
        description, config = copy_for(model)
        requested = config.joints.names[1::2]
        guards = collision.collision_guard(description, config, requested)
        assert isinstance(guards, tuple) and len(guards) == len(requested)
        assert all(isinstance(item, FailWhen) and isinstance(item.predicate, InCollision) for item in guards)
        assert {item.predicate.joint for item in guards} == set(requested)
        assert all(item.reason and item.predicate.joint in item.reason for item in guards)
        first = collision.detector_settings(description, config)
        second = collision.detector_settings(description, config)
        assert isinstance(first, Mapping) and dict(first) == dict(second)
        thresholds = np.asarray(first["collision_nm"], dtype=float)
        assert thresholds.size in (1, len(config.joints.names))
        assert np.isfinite(thresholds).all() and (thresholds > 0).all()
    assert acceptance_plan()[0].to_dict() == acceptance_plan()[0].to_dict()


def _diagnostic_bridge(joints, settings):
    from robot_diagnostics.stock.jtc import JtcConfig, JtcMonitor, JtcTick

    monitor = JtcMonitor(JtcConfig(**dict(settings)), joints)

    class DiagnosticBridge:
        def contact(self, state, previous_command, time_s):
            if previous_command is None:
                return {}
            # The previous command is the reference that produced the measured reply.
            tick = JtcTick(t=time_s, q_target=previous_command.position, q=state.position,
                           qd_target=previous_command.velocity, qd=state.velocity,
                           effort_target=previous_command.feedforward_effort, effort=state.effort,
                           max_effort=previous_command.max_effort)
            flags = monitor.step(tick)["collision"]
            return dict(zip(state.name, map(bool, flags), strict=True))

    return DiagnosticBridge()


def _scene_factory(start, wall_angle):
    import mujoco
    from robot_controllers.bench.ur5e import MODEL_PATH, TOOL_SITE, tool_position

    wall_position = normal = None
    if wall_angle is not None:
        contact_pose = (wall_angle, *start[1:])
        wall_position = tool_position(contact_pose)
        normal = tool_position(start) - wall_position
        normal /= np.linalg.norm(normal)

    def build(payload, truth):
        assert payload == 0.0
        scene = mujoco.MjSpec.from_file(str(MODEL_PATH))
        tool = scene.site(TOOL_SITE)
        # The stock bench is contact-free. A massless sphere at the tool and one world plane supply the physical pair.
        tool.parent.add_geom(name="collision_probe", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                             pos=tool.pos, size=(0.015, 0, 0), contype=1, conaffinity=2, mass=0)
        if wall_position is not None:
            scene.worldbody.add_geom(name="hidden_wall", type=mujoco.mjtGeom.mjGEOM_PLANE,
                                     pos=wall_position, zaxis=normal, size=(1, 1, 0.01), contype=2, conaffinity=1)
        model = scene.compile()
        model.dof_armature[:] = truth.armature_kg_m2
        model.dof_damping[:] = truth.damping_nm_s_rad
        model.dof_frictionloss[:] = truth.frictionloss_nm
        return model

    return build


def _watch_contact(plant, monkeypatch):
    first_contact = []
    if plant._mujoco.mj_name2id(plant._model, plant._mujoco.mjtObj.mjOBJ_GEOM, "hidden_wall") < 0:
        return first_contact
    wall_id = plant._model.geom("hidden_wall").id
    stock_advance = plant.advance
    physics_step = plant._dt
    force = np.empty(6)

    def advance(target):
        # Read the contact pair every physics step until first impact. Preserve the stock integrator and board clock.
        while not first_contact and plant._now < target - 1e-10:
            before = plant._now
            stock_advance(min(target, before + physics_step))
            for index, contact in enumerate(plant._data.contact):
                if wall_id in contact.geom and contact.efc_address >= 0:
                    plant._mujoco.mj_contactForce(plant._model, plant._data, index, force)
                    if force[0] > 0:
                        first_contact.append(before)
                        break
        stock_advance(target)

    monkeypatch.setattr(plant, "advance", advance)
    return first_contact


def _run_move(monkeypatch, seed, *, obstacle, guard_enabled=True):
    from robot_controllers.bench.ur5e import UR5E_HOME_Q, Ur5ePathScript, ur5e_board_config
    from robot_msgs.control import JointCommand, JointCommandController, JointCommandSequence, run_sequence
    from robot_msgs.control.primitives import Command, Condition, Elapsed
    from robot_skills.skills.conditions.collision import collision_guard, detector_settings
    from sim2real.hardware import Ur5eWorld

    random = Random(seed)
    start_pan = random.uniform(-0.12, 0.12)
    direction = random.choice((-1.0, 1.0))
    distance = direction * random.uniform(0.27, 0.34)
    speed = random.uniform(0.32, 0.47)
    wall_angle = start_pan + distance * random.uniform(0.58, 0.82) if obstacle else None
    start = (start_pan, *UR5E_HOME_Q[1:])
    target = (start_pan + distance, *start[1:])
    script = Ur5ePathScript(round(abs(distance) / speed, 2), (start, target), hold_s=0.16, rest_s=0.2)
    (_, trajectory), = script(start)
    world = Ur5eWorld(start_q={PAN: start_pan}, seed=seed, model_factory=_scene_factory(start, wall_angle))
    description, config = copy_for("ur5e")
    with open_twin("ur5e", world) as hardware:
        plant = hardware.backend.plant
        contacts = _watch_contact(plant, monkeypatch)
        detector = _diagnostic_bridge(hardware.joint_names, detector_settings(description, config))
        controller = JointCommandController(hardware.joint_names, detector=detector)
        drives = tuple(JointCommand.follow(name, trajectory, max_effort=cap)
                       for name, cap in zip(hardware.joint_names, ur5e_board_config().torque_cap_nm, strict=True))
        guards = collision_guard(description, config, hardware.joint_names)
        condition = Condition((Elapsed(duration=script.duration_s),), fail=guards)
        if not guard_enabled:
            condition = condition.replace(fail=())
        plan = JointCommandSequence(joint_names=hardware.joint_names, steps=(Command(drives), condition))
        run = run_sequence(hardware, plan, controller=controller)
        # One normal physics advance follows the terminal controller tick. Recover its send time on the same clock as the wall.
        sent_s = hardware.backend._time - hardware.period_s
        return run, contacts, sent_s, target[0]


def _assert_collision(run, contacts, sent_s):
    assert contacts, "no physical impact reached the independent MuJoCo oracle"
    assert run.result.status == "aborted", f"physical contact escaped the guard: {run.result.reason}"
    assert PAN in run.result.reason, run.result.reason
    latency_s = sent_s - contacts[0]
    print(f"physical contact {contacts[0]:.5f} s, abort {sent_s:.5f} s, latency {latency_s * 1000:.2f} ms")
    assert 0 <= latency_s <= MAX_LATENCY_S


@twin
@pytest.mark.parametrize("seed", COLLISION_SEEDS)
def test_hidden_obstacle_aborts_within_forty_milliseconds(monkeypatch, seed):
    run, contacts, sent_s, _ = _run_move(monkeypatch, seed, obstacle=True)
    _assert_collision(run, contacts, sent_s)


@twin
def test_ten_free_ur5e_moves_have_no_false_alarms(monkeypatch):
    errors = []
    for seed in range(510, 520):
        run, contacts, _, target = _run_move(monkeypatch, seed, obstacle=False)
        assert not contacts and run.result.status == "done", (seed, run.result.reason)
        errors.append(math.degrees(abs(run.states[-1].truth.of(PAN) - target)))
    assert max(errors) < 0.5, errors
    print(f"zero false alarms in {len(errors)} free moves; max true endpoint error {max(errors):.5f}°")


@twin
def test_removing_guard_from_same_plan_fails_the_contact_gate(monkeypatch):
    run, contacts, sent_s, _ = _run_move(monkeypatch, COLLISION_SEEDS[0], obstacle=True, guard_enabled=False)
    assert contacts and run.result.status == "done", run.result.reason
    with pytest.raises(AssertionError, match="physical contact escaped the guard"):
        _assert_collision(run, contacts, sent_s)
    print(f"guard-deletion mutant carried on {(sent_s - contacts[0]) * 1000:.2f} ms after physical impact")
