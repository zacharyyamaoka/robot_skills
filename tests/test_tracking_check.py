"""T2: tracking RMS agrees with physical truth, and half stiffness fails.

    BAM_LANE_NO_DEVICES=1 CAPMIG_DEPENDENCIES=/home/bam/worktrees/capmig/verification/wave3-base bash /tmp/capmig-run-lane /home/bam/worktrees/capmig/T2 robot_skills tests/test_tracking_check.py

The nominal RobotConfig supplies a JointTrajectory as ``tracking_tape``.
The caller retains that exact reference beside each SequenceRun and passes
``((tape, run), ...)`` to the identifier. It only sees encoder samples. The
ruler aligns the tape's first waypoint to the first control tick of a run
that starts at that waypoint, then independently computes RMS from the
simulator's physical angles at the acquired timestamps. On both stock bench
paths reported RMS must agree within 5%. A second world changes only board
kp, and the same skill plan must detect its loss of tracking.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from purity import names_in
from twins import copy_for, open_twin


twin = pytest.mark.skipif(
    any(importlib.util.find_spec(name) is None for name in ("mujoco", "robot_controllers")),
    reason="the tracking truth cases need the two MuJoCo bench twins",
)

# WHY 0.35° here: the independent fixture probe bounded healthy RMS below
# 0.29° and half-kp RMS above 0.37° on both tapes. The bracket checks fixture
# separation. The skill owns its report gate.
PHYSICAL_BRACKET_RAD = math.radians(0.35)


def _pure_copy():
    from robot_msgs.trajectory import JointTrajectory

    description, config = copy_for("ur5e")
    joints = config.joints.names
    positions = np.zeros((3, len(joints)))
    positions[1, 0] = 0.05
    # A nonzero tape origin checks that playback measures duration since the first waypoint.
    tape = JointTrajectory(t=[2.0, 2.125, 2.5], joint_names=joints, positions=positions)
    return description, config.with_components(tracking_tape=tape), tape


def acceptance_plan():
    """Construct a deterministic tracking plan from public inputs in a clean process."""
    from robot_skills.skills.verify.tracking_check import tracking_check_sequence

    description, config, _ = _pure_copy()
    return tracking_check_sequence(description, config), description


def _check_follow(sequence, tape):
    from robot_msgs.control import JointCommandSequence
    from robot_msgs.control.primitives import Command

    assert isinstance(sequence, JointCommandSequence)
    assert set(sequence.joints) == set(tape.joint_names)
    commands = tuple(
        command for step in sequence.primitives if isinstance(step, Command)
        for command in step.commands if command.mode == "follow"
    )
    assert commands and {command.joint for command in commands} == set(tape.joint_names)
    assert all(command.trajectory == tape for command in commands)


def test_tracking_plan_is_pure_and_replays_the_supplied_reference():
    from robot_skills.skills.verify import tracking_check

    source = Path(tracking_check.__file__).read_text()
    assert names_in(source) == ([], [])
    for node in ast.parse(source).body:
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] != "robot_msgs" for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "robot_msgs"
    first, _ = acceptance_plan()
    second, _ = acceptance_plan()
    _, _, tape = _pure_copy()
    _check_follow(first, tape)
    assert json.dumps(first.to_dict(), separators=(",", ":")) == json.dumps(second.to_dict(), separators=(",", ":"))


def test_report_is_rms_about_the_tape_on_the_acquisition_clock():
    from robot_models.results import TrackingReport
    from robot_msgs.control import JointCommandResult, ServoState
    from robot_msgs.control.run import SequenceRun
    from robot_msgs.std import Header
    from robot_skills.skills.verify.tracking_check import identify_tracking

    description, _, tape = _pure_copy()
    # The first two columns have opposing signed errors. A signed mean, a
    # peak, or interpreting the acquisition timestamp as tape time cannot pass.
    error = np.zeros_like(tape.positions)
    error[:, :2] = np.radians([[0.1, -0.1], [-0.2, 0.2], [0.3, -0.3]])
    states = [ServoState(name=tape.joint_names, position=position, header=Header(stamp=25 + elapsed))
              for elapsed, position in zip(tape.t - tape.t[0], tape.positions + error, strict=True)]
    run = SequenceRun("clock fixture", "done", JointCommandResult(status="done"), states=states)
    report = identify_tracking(description, ((tape, run),))
    expected = float(np.sqrt(np.mean(error ** 2)))
    assert isinstance(report, TrackingReport)
    assert report.rms_error_rad == pytest.approx(expected)


@cache
def _bench_fixture(robot):
    description, config = copy_for(robot)
    if robot == "fivebar":
        from robot_controllers.bench.arm_tapes import TapeScript
        from robot_controllers.bench.fivebar import ARM_NAME, FIVEBAR_HOME_Q, PATH_TAPE, fivebar_board_config
        from sim2real.hardware import FivebarWorld
        from sim2real.hardware.fivebar_twin import BAM_JOINT_ROLES

        _, tape = TapeScript(PATH_TAPE, ARM_NAME)(np.asarray(FIVEBAR_HOME_Q))[0]
        start = dict(zip(tape.joint_names, tape.positions[0], strict=True))
        urdf_names = {role: joint for joint, role in BAM_JOINT_ROLES.items()}
        tape = tape.replace(joint_names=tuple(urdf_names[role] for role in tape.joint_names))
        board = fivebar_board_config()
        world = FivebarWorld
    else:
        from robot_controllers.bench.ur5e import UR5E_HOME_Q, Ur5ePathScript, ur5e_board_config
        from sim2real.hardware import Ur5eWorld

        # WHY retime the stock U1 waypoints: at 1.2 s/leg, encoder age alone
        # put the measured RMS 5.08% from truth, outside this test's 5% ruler.
        _, tape = Ur5ePathScript(move_s=1.4)(np.asarray(UR5E_HOME_Q))[0]
        start = dict(zip(tape.joint_names, tape.positions[0], strict=True))
        board = ur5e_board_config()
        world = Ur5eWorld
    assert not tape.limit_violations(description.joint_limits().select(tape.joint_names))
    return description, config.with_components(tracking_tape=tape), tape, world, board, start


def _physical_rms(tape, run, issued):
    stamps = np.array([state.header.stamp for state in run.states])
    elapsed = stamps - stamps[0]
    assert len(elapsed) > 200 and np.all(np.diff(elapsed) > 0)
    assert elapsed[-1] >= tape.duration - 1e-8
    active = elapsed <= tape.duration + 1e-8
    reference = np.column_stack([
        np.interp(elapsed, tape.t - tape.t[0], axis) for axis in tape.positions.T
    ])
    # Verify the actual wire targets match the independent tape clock. The
    # callback pairs each tick with the next reply, so align it to states[:-1].
    targets = np.array([[command.position[command.name.index(name)] for name in tape.joint_names]
                        for command in issued])
    assert len(targets) == len(stamps) - 1
    matching = elapsed[:-1] < tape.duration - 1e-8
    np.testing.assert_allclose(targets[matching], reference[:-1][matching], rtol=0, atol=1e-8)
    physical = np.array([[state.truth.of(name) for name in tape.joint_names] for state in run.states])
    return float(np.sqrt(np.mean((physical[active] - reference[active]) ** 2)))


@twin
@pytest.mark.parametrize("robot", ["fivebar", "ur5e"])
def test_tracking_report_scores_twin_truth_and_refuses_half_kp(robot):
    from robot_models.results import TrackingReport
    from robot_msgs.control import run_sequence
    from robot_skills.skills.verify.tracking_check import identify_tracking, tracking_check_sequence

    description, config, tape, world, board, start = _bench_fixture(robot)
    sequence = tracking_check_sequence(description, config)
    _check_follow(sequence, tape)
    for factor in (1.0, 0.5):
        hidden_board = replace(board, kp_nm_rad=tuple(factor * gain for gain in board.kp_nm_rad))
        issued = []
        with open_twin(robot, world(start_q=start, board_config=hidden_board)) as hardware:
            run = run_sequence(hardware, sequence, max_seconds=tape.duration + 2,
                               on_tick=lambda tick, _state: issued.append(tick.command))

        # Both tapes finish with half kp as well. The report must catch bad
        # tracking, even though completion alone would pass the altered run.
        assert run.status == "done", run.result
        expected = _physical_rms(tape, run, issued)
        measured = replace(run, states=[state.replace(truth=None) for state in run.states])
        report = identify_tracking(description, ((tape, measured),))
        assert isinstance(report, TrackingReport) and report.rms_error_rad is not None
        relative = abs(report.rms_error_rad - expected) / expected
        print(f"{robot} kp ×{factor:g}: physical RMS {math.degrees(expected):.6f}°, "
              f"reported {math.degrees(report.rms_error_rad):.6f}°, disagreement {relative:.3%}, ok={report.ok}")
        assert relative <= 0.05
        assert (expected < PHYSICAL_BRACKET_RAD) == (factor == 1.0)
        assert report.ok is (factor == 1.0), report
        if factor != 1.0:
            assert any(word in report.detail.lower() for word in ("tracking", "rms", "error", "limit")), report
