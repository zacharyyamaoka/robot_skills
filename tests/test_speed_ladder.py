"""T3 speed ladders on the stock UR5e MuJoCo twin.

    BAM_LANE_NO_DEVICES=1 CAPMIG_DEPENDENCIES=/home/bam/worktrees/capmig/verification/wave4-deps bash /tmp/capmig-run-lane /home/bam/worktrees/capmig/T3 robot_skills tests/test_speed_ladder.py

The nominal tape, requested speeds, robot description and copy config stay
fixed. Only the simulator receives the shoulder's torque limit. An unguarded
stock follow and physical joint angles establish the tracking boundary.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from purity import names_in
from twins import copy_for, open_twin


TWIN = pytest.mark.skipif(
    any(importlib.util.find_spec(name) is None for name in ("mujoco", "robot_controllers")),
    reason="speed-ladder physics needs the stock MuJoCo UR5e bench",
)
SPEEDS = (0.25, 0.4375, 0.625, 0.8125, 1.0)
SHOULDER = "shoulder_lift_joint"
# The stock JTC diagnostic path tolerance, with the D2 tracking dwell.
TRACKING_LIMIT_RAD = 0.05
TRACKING_DWELL_S = 0.010


def _tracking_guards(sequence):
    from robot_msgs.control.primitives import Condition, TrackingError

    return [
        guard
        for step in sequence.primitives if isinstance(step, Condition)
        for guard in step.fail if isinstance(guard.predicate, TrackingError)
    ]


def _nominal_tape(joints):
    from robot_msgs.trajectory import JointTrajectory

    offsets = np.linspace(0.01, 0.04, len(joints))
    return JointTrajectory(
        joint_names=joints, t=[0.0, 0.5, 1.0],
        positions=[np.zeros_like(offsets), offsets, np.zeros_like(offsets)],
        velocities=[np.zeros_like(offsets), offsets, np.zeros_like(offsets)],
    )


def acceptance_plan():
    """Representative pure plan for the dispatcher's separate-process check."""
    from robot_skills.skills.verify.speed_ladder import speed_ladder_sequences

    description, config = copy_for("pendulum")
    tape = _nominal_tape(config.joints.names)
    return speed_ladder_sequences(description, config, tape, SPEEDS)[0], description


@pytest.mark.parametrize("robot", ("pendulum", "fivebar"))
def test_pure_rungs_retime_the_same_path_and_guard_each_follow(robot):
    from robot_msgs.control import JointCommandSequence
    from robot_msgs.control.primitives import Command, FailWhen
    from robot_skills.skills.verify import speed_ladder

    source = Path(speed_ladder.__file__).read_text()
    assert names_in(source) == ([], [])
    for node in ast.parse(source).body:
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] != "robot_msgs" for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "robot_msgs"

    description, config = copy_for(robot)
    tape = _nominal_tape(config.joints.names)
    plans = speed_ladder.speed_ladder_sequences(description, config, tape, SPEEDS)
    repeat = speed_ladder.speed_ladder_sequences(description, config, tape, SPEEDS)
    assert isinstance(plans, tuple) and len(plans) == len(SPEEDS)
    assert json.dumps([plan.to_dict() for plan in plans]) == json.dumps([plan.to_dict() for plan in repeat])
    for plan, speed in zip(plans, SPEEDS, strict=True):
        assert isinstance(plan, JointCommandSequence)
        drives = [
            drive
            for step in plan.primitives if isinstance(step, Command)
            for drive in step.commands if drive.mode == "follow"
        ]
        assert {drive.joint for drive in drives} == set(tape.joint_names)
        for drive in drives:
            planned_column = drive.trajectory.joint_names.index(drive.joint)
            nominal_column = tape.joint_names.index(drive.joint)
            np.testing.assert_allclose(drive.trajectory.t, tape.t / speed)
            np.testing.assert_array_equal(drive.trajectory.positions[:, planned_column],
                                          tape.positions[:, nominal_column])
            np.testing.assert_allclose(drive.trajectory.velocities[:, planned_column],
                                       tape.velocities[:, nominal_column] * speed)
        guards = _tracking_guards(plan)
        assert guards and all(isinstance(guard, FailWhen) and guard.reason.strip() for guard in guards)
        assert {joint for guard in guards for joint in guard.predicate.joints} == set(tape.joint_names)
        for guard in guards:
            assert guard.predicate.max == pytest.approx(TRACKING_LIMIT_RAD)
            assert guard.predicate.dwell == pytest.approx(TRACKING_DWELL_S)


def _ur5e_tape():
    from robot_controllers.bench.ur5e import UR5E_HOME_Q, Ur5ePathScript

    start = UR5E_HOME_Q
    offsets = (0.40, -0.40, -0.28, 0.10, 0.0, 0.0)
    target = tuple(angle + offset for angle, offset in zip(start, offsets, strict=True))
    script = Ur5ePathScript(0.5625, (start, target, start), hold_s=0.15625, rest_s=0.15625)
    (_, tape), = script(start)
    return tape


def _hidden_world(tape, shoulder_cap_nm):
    from dataclasses import replace

    from robot_controllers.bench.ur5e import ur5e_board_config
    from sim2real.hardware import Ur5eWorld

    # WHY a fixed torque cap: increasing speed raises the demanded shoulder torque,
    # so tracking can fail physically. The fixture never branches on a rung label.
    boards = ur5e_board_config()
    caps = list(boards.torque_cap_nm)
    caps[tape.joint_names.index(SHOULDER)] = shoulder_cap_nm
    return Ur5eWorld(
        start_q=dict(zip(tape.joint_names, tape.positions[0], strict=True)),
        board_config=replace(boards, torque_cap_nm=tuple(caps)),
        seed=153,
    )


def _record(monkeypatch, sequence, tape, world):
    from robot_msgs.control import run_sequence

    physical = []
    with open_twin("ur5e", world) as hardware, monkeypatch.context() as patch:
        read_twin = hardware.read

        def read_encoders():
            sample = read_twin()
            physical.append(sample.truth)
            return sample.replace(truth=None)

        patch.setattr(hardware, "read", read_encoders)
        run = run_sequence(hardware, sequence, max_seconds=tape.duration + 2.0)
    times = np.asarray([sample.header.stamp for sample in physical])
    times -= times[0]
    reference = np.column_stack([np.interp(times, tape.t, column) for column in tape.positions.T])
    measured = np.asarray([[sample.of(joint) for joint in tape.joint_names] for sample in physical])
    return run, times, np.abs(reference - measured)


def _first_breach(times, errors, joints):
    # Ignore one-sample excursions by timing each joint's uninterrupted breach.
    for index, now in enumerate(times):
        dwell_start = times.searchsorted(now - TRACKING_DWELL_S + 1e-9, side="left") - 1
        if dwell_start >= 0:
            held = np.flatnonzero(np.all(errors[dwell_start:index + 1] > TRACKING_LIMIT_RAD, axis=0))
            if len(held):
                return float(now), joints[held[0]]
    return None


def _check_first_trip(run, times, breach, guard_reasons):
    elapsed, joint = breach
    assert run.result is not None and run.result.status == "aborted", "physical tracking breach escaped the guard"
    reason = run.result.reason
    assert any(label in reason and joint in reason.replace(label, "", 1) for label in guard_reasons), reason
    sample_period = times[1] - times[0]
    assert abs(times[-1] - elapsed) <= 3.0 * sample_period, (times[-1], elapsed, joint)


@TWIN
@pytest.mark.parametrize(
    ("shoulder_cap_nm", "expected_last_good"),
    [(40.0, 0.4375), (48.0, 0.625), (150.0, 1.0)],
    ids=("earlier-trip", "later-trip", "all-clear"),
)
def test_hidden_ur5e_tracking_boundary(monkeypatch, shoulder_cap_nm, expected_last_good):
    from robot_models.results import TrackingReport
    from robot_msgs.control import JointCommand, JointCommandSequence
    from robot_msgs.control.primitives import Command, Condition, Elapsed, TrackingError
    from robot_skills.skills.verify.speed_ladder import identify_rung, speed_ladder_sequences

    description, config = copy_for("ur5e")
    tape = _ur5e_tape()
    world = _hidden_world(tape, shoulder_cap_nm)
    plans = speed_ladder_sequences(description, config, tape, SPEEDS)
    limits = description.joint_limits().select(tape.joint_names)
    oracle = []
    for speed in SPEEDS:
        expected_tape = tape.time_scaled(1.0 / speed)
        assert expected_tape.limit_violations(limits) == ()
        follows = tuple(JointCommand.follow(joint, expected_tape) for joint in tape.joint_names)
        wait = Condition((Elapsed(duration=expected_tape.duration),))
        reference = JointCommandSequence(joint_names=tape.joint_names, steps=(Command(follows), wait))
        run, times, errors = _record(monkeypatch, reference, expected_tape, world)
        assert run.result is not None and run.result.status == "done"
        oracle.append((_first_breach(times, errors, tape.joint_names), math.degrees(float(errors.max()))))
    assert [breach is None for breach, _ in oracle] == [speed <= expected_last_good for speed in SPEEDS]

    guards_by_rung = [_tracking_guards(plan) for plan in plans]
    assert len(guards_by_rung) == len(SPEEDS) and all(guards_by_rung)
    last_good = None
    for plan, speed, (breach, peak), guards in zip(plans, SPEEDS, oracle, guards_by_rung, strict=True):
        expected_tape = tape.time_scaled(1.0 / speed)
        run, times, errors = _record(monkeypatch, plan, expected_tape, world)
        report = identify_rung(description, run)
        assert isinstance(report, TrackingReport)
        assert report.speed_scale == pytest.approx(speed)
        measured_peak = math.degrees(float(errors.max()))
        print(f"{shoulder_cap_nm:g} N·m, {speed:g}×: unguarded truth {peak:.3f}°, "
              f"guarded truth {measured_peak:.3f}°, {run.status}")
        if breach is None:
            assert run.result is not None and run.result.status == "done"
            assert report.ok and _first_breach(times, errors, tape.joint_names) is None
            last_good = report.speed_scale
            continue

        reasons = [guard.reason for guard in guards]
        _check_first_trip(run, times, breach, reasons)
        assert not report.ok and breach[1] in report.detail

        def remove_tracking_guard(step):
            return step.replace(fail=tuple(guard for guard in step.fail
                                           if not isinstance(guard.predicate, TrackingError)))

        mutant_steps = tuple(remove_tracking_guard(step) if isinstance(step, Condition) else step
                             for step in plan.primitives)
        mutant = plan.replace(steps=mutant_steps)
        unchecked, mutant_times, mutant_errors = _record(monkeypatch, mutant, expected_tape, world)
        assert _first_breach(mutant_times, mutant_errors, tape.joint_names) is not None
        with pytest.raises(AssertionError, match="physical tracking breach escaped the guard"):
            _check_first_trip(unchecked, mutant_times, breach, reasons)
        print(f"guard deletion at {speed:g}× ran {mutant_times[-1] - breach[0]:.3f} s past the physical breach")
        break
    assert last_good == pytest.approx(expected_last_good)
    print(f"{shoulder_cap_nm:g} N·m: last good {last_good:g}×, hidden rung error "
          f"{abs(last_good - expected_last_good):g}×")
