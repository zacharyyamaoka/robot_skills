"""Hold gravity-loaded five-bar axes through a class-A controller abort.

Run device-free with the isolated interpreter in tests/twins.py and this
lane's source paths. The controller receives encoder samples alone. Two
hidden starts and payloads test a bare position hold at the stock board gains.
The donor's abort classes describe an arm-wide hold on a controller fault
(bam_ws 01a2d07de, bam_homing/arm_safety.py).
"""

from __future__ import annotations

import importlib.util
import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
from purity import names_in
from robot_msgs.control import (
    Command,
    Condition,
    Elapsed,
    JointCommand,
    JointCommandController,
    JointCommandSequence,
    run_sequence,
)
from robot_msgs.control.joint_command_controller import FaultPolicy
from robot_msgs.control.primitives import FailWhen
from twins import copy_for, open_twin


LOADED = {"J1": "revolute_3", "J2": "revolute_6", "C1": "revolute_7"}
ABORT_REASON = "simulated supervisor requested controller abort"
MAX_DRIFT_DEG = 1.0
OBSERVE_S = 1.0


def _policy_and_guards(description, config):
    from robot_skills.skills.conditions import arm_safety

    return arm_safety.fault_policy(description, config), arm_safety.admission_guards(description, config)


def _abort_plan(config, guards):
    from robot_controllers.bench.fivebar import FIVEBAR_JOINTS, fivebar_board_config
    from sim2real.hardware.fivebar_twin import BAM_JOINT_ROLES

    caps = dict(zip(FIVEBAR_JOINTS, fivebar_board_config().torque_cap_nm, strict=True))
    holds = tuple(JointCommand.hold(joint, max_effort=caps[BAM_JOINT_ROLES[joint]]) for joint in config.joints.names)
    trip = FailWhen(Elapsed(duration=0.45), reason=ABORT_REASON)
    return JointCommandSequence(
        name="five-bar supervisor abort",
        joint_names=config.joints.names,
        steps=(Command(holds), Condition(Elapsed(duration=2.0), fail=(*guards, trip))),
    )


def acceptance_plan():
    """Build the nominal guarded hold for the dispatcher's byte comparison."""
    description, config = copy_for("fivebar")
    _, guards = _policy_and_guards(description, config)
    return _abort_plan(config, guards), description


def test_arm_policy_is_pure_and_declares_holds_on_loaded_axes():
    from robot_skills.skills.conditions import arm_safety

    description, config = copy_for("fivebar")
    policy, guards = _policy_and_guards(description, config)
    repeated_policy, repeated_guards = _policy_and_guards(description, config)
    assert names_in(Path(arm_safety.__file__).read_text()) == ([], [])
    assert isinstance(policy, FaultPolicy) and policy == repeated_policy
    assert set(policy.on_abort) <= set(config.joints.names)
    assert all(policy.on_abort.get(joint) == "hold" for joint in LOADED.values())
    assert isinstance(guards, tuple) and all(isinstance(guard, FailWhen) for guard in guards)
    assert json.dumps(_abort_plan(config, guards).to_dict()) == json.dumps(_abort_plan(config, repeated_guards).to_dict())


TWIN = pytest.mark.skipif(importlib.util.find_spec("mujoco") is None, reason="five-bar twin requires MuJoCo")


class _MeasuredOnlyTwin:
    """Keep simulator truth on the test side of the controller boundary."""

    def __init__(self, twin):
        self._twin = twin
        self.joint_names = twin.joint_names
        self.period_s = twin.period_s
        self.simulated = twin.simulated
        self.truth = []

    def read(self):
        state = self._twin.read()
        assert state.truth is not None and state.truth.header.stamp == state.header.stamp
        self.truth.append(state.truth)
        return state.replace(truth=None)

    def write(self, command, defines):
        self._twin.write(command, defines)


def _after_abort(plan, policy, world):
    with open_twin("fivebar", world) as twin:
        measured = _MeasuredOnlyTwin(twin)
        controller = JointCommandController(measured.joint_names, fault_policy=policy)
        commands = []
        run = run_sequence(measured, plan, controller=controller, on_tick=lambda tick, _state: commands.append(tick.command))
        assert run.result.status == "aborted" and run.result.reason == ABORT_REASON
        assert len(commands) == len(measured.truth) - 1
        origin = measured.truth[-2]  # The sensor sample used to issue the terminal abort command.
        first_abort_command = len(commands) - 1
        state = run.states[-1]
        # WHY keep the same writer after run_sequence returns: a latched abort
        # action must hold through the next second of physics, not only its first packet.
        for _ in range(math.ceil(OBSERVE_S / measured.period_s) - 1):
            tick = controller.tick(state, measured.period_s)
            commands.append(tick.command)
            measured.write(tick.command, tick.defines)
            state = measured.read()
        assert measured.truth[-1].header.stamp - origin.header.stamp == pytest.approx(OBSERVE_S, abs=1e-9)
        return origin, measured.truth[first_abort_command + 1 :], commands[first_abort_command:]


def _hidden_world(j2_deg, c1_deg, payload_kg):
    from sim2real.hardware import FivebarWorld

    # These two poses put real gravity torque on J2 without requiring calibrated
    # feed-forward to fit the donor's hold criterion at the stock stiffness.
    return FivebarWorld(
        start_q={"j2": math.radians(j2_deg), "c1": math.radians(c1_deg)},
        encoder_offset={"j1": 0.04, "j2": -0.05, "c1": 0.07},
        payload_kg=payload_kg,
    )


def _peak_excursions(origin, samples):
    return {
        role: max(abs(math.degrees(sample.of(joint) - origin.of(joint))) for sample in samples)
        for role, joint in LOADED.items()
    }


@TWIN
@pytest.mark.parametrize(("j2_deg", "c1_deg", "payload_kg"), [(0, 70, 0.10), (10, 90, 0.23)])
def test_class_a_abort_holds_loaded_axes_for_one_second(j2_deg, c1_deg, payload_kg):
    description, config = copy_for("fivebar")
    policy, guards = _policy_and_guards(description, config)
    origin, samples, commands = _after_abort(_abort_plan(config, guards), policy, _hidden_world(j2_deg, c1_deg, payload_kg))
    excursions = _peak_excursions(origin, samples)
    print(f"Hidden J2/C1 {j2_deg}°/{c1_deg}°, {payload_kg:.2f} kg, peak held excursion (°): {excursions}")
    for joint in LOADED.values():
        targets = []
        for command in commands:
            axis = command.name.index(joint)
            assert command.mode[axis] == "position", (joint, command.mode[axis])
            assert math.isfinite(command.position[axis]) and command.max_effort[axis] > 0, joint
            targets.append(command.position[axis])
        assert max(targets) == min(targets), joint
    assert max(excursions.values()) < MAX_DRIFT_DEG, excursions


@TWIN
def test_braking_everything_fails_the_same_truth_limit():
    description, config = copy_for("fivebar")
    policy, guards = _policy_and_guards(description, config)
    mutant = replace(policy, on_abort=dict.fromkeys(config.joints.names, "brake"))
    origin, samples, _ = _after_abort(_abort_plan(config, guards), mutant, _hidden_world(10, 90, 0.23))
    excursions = _peak_excursions(origin, samples)
    j2 = LOADED["J2"]
    drop_deg = math.degrees(origin.of(j2) - samples[-1].of(j2))
    print(f"Brake-everything mutation: J2 fell {drop_deg:.6f}°, peak excursions (°): {excursions}")
    assert drop_deg >= MAX_DRIFT_DEG, excursions
