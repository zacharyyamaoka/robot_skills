"""Device-free C10 acceptance against the rack twin's hidden command latch.

Run from the dispatcher environment documented in tests/twins.py:

    env BAM_LANE_NO_DEVICES=1 CAPMIG_DEPENDENCIES=/home/bam/worktrees/capmig/verification/wave3-base bash /tmp/capmig-run-lane /home/bam/worktrees/capmig/C10 robot_skills tests/test_delay_probe.py

Identical nominal inputs and an identical host period drive two rack twins
whose command latch times differ by one period. An estimate must be within
one host period of each hidden delay and resolve the one-period change.
The input to identify_delay is a tuple of (emitted ServoCommands, SequenceRun)
pairs. Both are public command/measurement records on the same clock.
"""

from __future__ import annotations

import ast
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

import pytest

from purity import names_in
from twins import copy_for


HOST_PERIOD_S = 0.005
FAST_DELAY_S = 0.0
SLOW_DELAY_S = HOST_PERIOD_S
STAMP_TOLERANCE_S = 1e-9

twin = pytest.mark.skipif(
    any(find_spec(name) is None for name in ("bam_rack_twin", "mujoco")),
    reason="the CAN 11 rack twin uses the runtime in tests/twins.py",
)


def acceptance_plan():
    """Build a nominal plan for independently comparing its bytes."""
    from robot_skills.skills.system_id.delay_probe import delay_probe_sequence

    description, config = copy_for("rack")
    return delay_probe_sequence(description, config), description


def test_probe_is_a_pure_repeatable_joint_plan():
    from robot_msgs.control import JointCommandSequence
    from robot_skills.skills.system_id import delay_probe

    text = Path(delay_probe.__file__).read_text()
    assert names_in(text) == ([], [])
    for node in ast.parse(text).body:
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] != "robot_msgs" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "robot_msgs"
    first, _ = acceptance_plan()
    second, _ = acceptance_plan()
    _, config = copy_for("rack")
    assert isinstance(first, JointCommandSequence)
    assert first.joints == config.joints.names
    assert first.to_dict() == second.to_dict()


def _play(plan, hidden_delay_s, scene_dir):
    from bam_rack_twin.schedule import record_twin
    from robot_msgs.control import HardwareInterface, run_sequence
    from sim2real.hardware import MujocoConfig

    description, config = copy_for("rack")
    _, rack = record_twin(11)
    world = replace(rack, command_delay_s=hidden_delay_s)
    options = MujocoConfig(period_s=HOST_PERIOD_S, scene_dir=scene_dir, integral_scale=0.0)
    commands = []

    def collect(tick, _state):
        assert not tick.defines, "a latency probe does not change the joint frame"
        commands.append(tick.command)

    with HardwareInterface.from_robot_description(description, options, config=config, parameters=world) as hw:
        assert hw.simulated
        run = run_sequence(hw, plan, on_tick=collect)

    assert run.status == "done", run.result.reason
    stamps = [row.header.stamp for row in run.states]
    assert len(stamps) == len(commands) + 1
    assert stamps == pytest.approx([index * HOST_PERIOD_S for index in range(len(stamps))], abs=STAMP_TOLERANCE_S)
    assert [command.header.stamp for command in commands] == pytest.approx(stamps[:-1], abs=STAMP_TOLERANCE_S)
    # WHY strip truth: the fitter sees only the host writes and sensor replies,
    # and the two runs have identical sample cadence even with different latches.
    return tuple(commands), replace(run, states=[row.replace(truth=None) for row in run.states])


def _first_actuation(record):
    """Read a physical effort edge from public samples, independently of the fit."""
    _, run = record
    baseline = float(run.states[0].effort[0])
    deviations = [abs(float(row.effort[0]) - baseline) for row in run.states]
    peak = max(deviations)
    assert peak > 0.01, "the probe must create an observable effort response"
    index = next(index for index, excursion in enumerate(deviations) if excursion >= 0.1 * peak)
    return run.states[index].header.stamp


@twin
def test_identifies_hidden_delay_and_resolves_one_period_mutation(tmp_path):
    from robot_models.results import LatencyModel
    from robot_skills.skills.system_id.delay_probe import identify_delay

    plan, description = acceptance_plan()
    fast = _play(plan, FAST_DELAY_S, tmp_path)
    slow = _play(plan, SLOW_DELAY_S, tmp_path)
    # WHY observe the mutation before fitting: a change to the twin must have
    # reached actuation, even if a fitter returns a constant and ignores it.
    physical_shift_s = _first_actuation(slow) - _first_actuation(fast)
    assert physical_shift_s == pytest.approx(HOST_PERIOD_S, abs=STAMP_TOLERANCE_S)

    measured = []
    for record, hidden in ((fast, FAST_DELAY_S), (slow, SLOW_DELAY_S)):
        model = identify_delay(description, (record,))
        assert isinstance(model, LatencyModel)
        assert model.ok and model.delay_s is not None and model.delay_s >= 0.0, model.detail
        error = abs(model.delay_s - hidden)
        print(f"Hidden latch {1e3 * hidden:.3f} ms, identified {1e3 * model.delay_s:.3f} ms, "
              f"absolute error {1e3 * error:.3f} ms, host period {1e3 * HOST_PERIOD_S:.3f} ms")
        assert error <= HOST_PERIOD_S + STAMP_TOLERANCE_S
        measured.append(model.delay_s)

    shift_s = measured[1] - measured[0]
    print(f"Latch mutation moved the effort edge {1e3 * physical_shift_s:.3f} ms "
          f"and the fitted delay {1e3 * shift_s:.3f} ms")
    assert shift_s >= HOST_PERIOD_S - STAMP_TOLERANCE_S, "the fit must distinguish a one-period change"
    assert abs(shift_s - physical_shift_s) <= HOST_PERIOD_S + STAMP_TOLERANCE_S
