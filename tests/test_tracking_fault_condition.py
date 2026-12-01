"""D2 tracking faults on the stock UR5e twin.

    BAM_LANE_NO_DEVICES=1 CAPMIG_DEPENDENCIES=/home/bam/worktrees/capmig/verification/wave3-base bash /tmp/capmig-run-lane /home/bam/worktrees/capmig/D2 robot_skills tests/test_tracking_fault_condition.py

The caller sets the path tolerance (rad) and dwell (s) in the nominal
``parameters`` mapping. The guard never receives the fault schedule or MuJoCo
truth. The latency ruler starts at the first suppressed motor-output sample
and ends at the controller's abort write, both on the simulator clock.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
from pathlib import Path
from random import Random

import numpy as np
import pytest

from purity import names_in
from twins import copy_for, open_twin


TWIN = pytest.mark.skipif(
    any(importlib.util.find_spec(name) is None for name in ("mujoco", "robot_controllers")),
    reason="tracking fault proof needs the stock MuJoCo UR5e bench",
)
LIFT = "shoulder_lift_joint"
ELBOW = "elbow_joint"
FAULT_SEEDS = (712, 725, 748, 786)
MAX_LATENCY_S = 0.040
# WHY this tolerance: a nominal 100 Hz bench followed the fixture within 0.0043
# rad. The deployment's guard can retain a different default for its own tapes.
FIXTURE_TOLERANCE_RAD = 0.005
FIXTURE_DWELL_S = 0.010


def _guard(description, config, joints):
    from robot_skills.skills.conditions.tracking_fault import tracking_fault

    return tracking_fault(description, config, joints, parameters={
        "path_tolerance_rad": FIXTURE_TOLERANCE_RAD,
        "tracking_dwell_s": FIXTURE_DWELL_S,
    })


def acceptance_plan():
    """Serialize the guard with stock plan types without opening a twin."""
    from robot_msgs.control import JointCommandSequence
    from robot_msgs.control.primitives import Condition, Elapsed

    description, config = copy_for("ur5e")
    joints = config.joints.names
    guard = _guard(description, config, joints)
    condition = Condition((Elapsed(duration=1.0),), fail=(guard,))
    return JointCommandSequence(joint_names=joints, steps=(condition,)), description


def test_stock_tracking_guard_is_pure_configurable_and_repeatable():
    from robot_msgs.control.primitives import FailWhen, TrackingError
    from robot_skills.skills.conditions import tracking_fault as module

    source = Path(module.__file__).read_text()
    assert names_in(source) == ([], [])
    for node in ast.parse(source).body:
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] != "robot_msgs" for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "robot_msgs"

    for robot in ("ur5e", "fivebar", "pendulum"):
        description, config = copy_for(robot)
        joints = config.joints.names[::2]
        default = module.tracking_fault(description, config, joints)
        configured = _guard(description, config, joints)
        for guard in (default, configured):
            assert isinstance(guard, FailWhen) and isinstance(guard.predicate, TrackingError)
            assert set(guard.predicate.joints) == set(joints)
            assert math.isfinite(guard.predicate.max) and guard.predicate.max > 0.0
            assert math.isfinite(guard.predicate.dwell) and guard.predicate.dwell >= 0.0
            assert guard.reason.strip()
        assert configured.predicate.max == FIXTURE_TOLERANCE_RAD
        assert configured.predicate.dwell == FIXTURE_DWELL_S

    first, _ = acceptance_plan()
    second, _ = acceptance_plan()
    first_bytes = json.dumps(first.to_dict(), separators=(",", ":")).encode()
    second_bytes = json.dumps(second.to_dict(), separators=(",", ":")).encode()
    assert first_bytes == second_bytes


def _tape(seed):
    from robot_controllers.bench.ur5e import UR5E_HOME_Q, Ur5ePathScript

    random = Random(seed)
    start = list(UR5E_HOME_Q)
    start[:3] = (random.uniform(-0.13, 0.13), random.uniform(-0.87, -0.73), random.uniform(1.05, 1.2))
    target = start.copy()
    target[0] += random.choice((-1, 1)) * random.uniform(0.05, 0.13)
    # A loaded lift/elbow motion opposed to gravity exposes torque loss within the 40 ms gate.
    target[1] -= random.uniform(0.13, 0.21)
    target[2] -= random.uniform(0.07, 0.14)
    move_s = random.uniform(0.79, 0.95)
    script = Ur5ePathScript(move_s, (tuple(start), tuple(target)), hold_s=0.21, rest_s=0.65)
    (_, trajectory), = script(start)
    return trajectory, script.hold_s + move_s * random.uniform(0.19, 0.43)


def _cut_motor(plant, joint, onset, patch):
    first_cut = []
    axis = plant.joint_names.index(joint)
    healthy_step = plant.boards.step

    def step(time_s, true_angles):
        torque = healthy_step(time_s, true_angles)
        if onset <= time_s < onset + 0.095:
            if not first_cut:
                first_cut.append((time_s, torque[axis]))
            # This value goes to MuJoCo qfrc_applied. Encoders still sample the evolving plant.
            torque[axis] = 0.0
        return torque

    patch.setattr(plant.boards, "step", step)
    return first_cut


def _run_follow(seed, monkeypatch, *, cut_joint=None, guard_enabled=True):
    from robot_controllers.bench.ur5e import ur5e_board_config
    from robot_msgs.control import JointCommand, JointCommandSequence, run_sequence
    from robot_msgs.control.primitives import Command, Condition, Elapsed
    from sim2real.hardware import Ur5eWorld

    description, config = copy_for("ur5e")
    tape, scheduled_cut = _tape(seed)
    joints = tape.joint_names
    assert not tape.limit_violations(description.joint_limits().select(joints))
    guard = _guard(description, config, joints)
    drives = tuple(JointCommand.follow(joint, tape, max_effort=cap)
                   for joint, cap in zip(joints, ur5e_board_config().torque_cap_nm, strict=True))
    wait = Condition((Elapsed(duration=tape.duration),), fail=(guard,))
    if not guard_enabled:
        wait = wait.replace(fail=())
    sequence = JointCommandSequence(joint_names=joints, steps=(Command(drives), wait))
    world = Ur5eWorld(start_q=dict(zip(joints, tape.positions[0], strict=True)), seed=seed)

    physical = []
    sends = []
    first_cut = []
    with open_twin("ur5e", world) as hardware, monkeypatch.context() as patch:
        plant = hardware.backend.plant
        if cut_joint is not None:
            first_cut = _cut_motor(plant, cut_joint, scheduled_cut, patch)
        read_simulated = hardware.read
        write_simulated = hardware.write

        def read_encoders():
            sample = read_simulated()
            physical.append(sample.truth)
            return sample.replace(truth=None)

        def write_command(command, defines):
            sends.append(hardware.backend._time)
            write_simulated(command, defines)

        patch.setattr(hardware, "read", read_encoders)
        patch.setattr(hardware, "write", write_command)
        run = run_sequence(hardware, sequence)
        if first_cut:
            time_s, effort = first_cut[0]
            axis = plant.joint_names.index(cut_joint)
            assert abs(effort) > 1.0 and plant._tau[round(time_s / plant._dt), axis] == 0.0

    times = np.array([sample.header.stamp for sample in physical])
    reference = np.column_stack([np.interp(times - times[0], tape.t, column) for column in tape.positions.T])
    actual = np.array([[sample.of(joint) for joint in joints] for sample in physical])
    return run, first_cut, sends[-1], guard.reason, np.max(np.abs(reference - actual), axis=0)


def _assert_detected(run, first_cut, last_sent, guard_reason, joint):
    assert first_cut, "hidden motor torque loss did not reach the physical oracle"
    assert run.result.status == "aborted", f"physical torque loss escaped the guard: {run.result.reason}"
    assert guard_reason in run.result.reason
    assert joint in run.result.reason.replace(guard_reason, "", 1), run.result.reason
    onset, removed_effort = first_cut[0]
    latency_s = last_sent - onset
    print(f"{joint}: removed {abs(removed_effort):.3f} N·m at {onset:.5f} s, "
          f"abort sent at {last_sent:.5f} s, latency {latency_s * 1000:.2f} ms")
    assert 0.0 <= latency_s <= MAX_LATENCY_S


@TWIN
@pytest.mark.parametrize("joint", (LIFT, ELBOW))
@pytest.mark.parametrize("seed", FAULT_SEEDS)
def test_detects_hidden_torque_loss_and_names_joint_within_forty_ms(monkeypatch, seed, joint):
    run, first_cut, last_sent, reason, _ = _run_follow(seed, monkeypatch, cut_joint=joint)
    _assert_detected(run, first_cut, last_sent, reason, joint)


@TWIN
def test_ten_clean_tapes_have_no_false_alarms(monkeypatch):
    peaks = []
    for seed in (*FAULT_SEEDS, *range(510, 516)):
        run, first_cut, _, _, error = _run_follow(seed, monkeypatch)
        assert not first_cut and run.result.status == "done", (seed, run.result.reason)
        peaks.append(float(error.max()))
    assert max(peaks) < FIXTURE_TOLERANCE_RAD, peaks
    print(f"zero false alarms in {len(peaks)} clean follows, max physical error {math.degrees(max(peaks)):.5f}°")


@TWIN
def test_deleting_guard_from_same_plan_fails_physical_ruler(monkeypatch):
    run, first_cut, last_sent, reason, error = _run_follow(FAULT_SEEDS[0], monkeypatch, cut_joint=LIFT, guard_enabled=False)
    assert first_cut and run.result.status == "done", run.result.reason
    assert last_sent - first_cut[0][0] > MAX_LATENCY_S
    assert error[run.states[0].name.index(LIFT)] > FIXTURE_TOLERANCE_RAD
    with pytest.raises(AssertionError, match="physical torque loss escaped the guard"):
        _assert_detected(run, first_cut, last_sent, reason, LIFT)
    print(f"guard-deletion mutant continued {(last_sent - first_cut[0][0]) * 1000:.2f} ms after torque loss")
