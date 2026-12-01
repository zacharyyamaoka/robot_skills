"""Device-free T4 claw soak acceptance.

    CAPMIG_DEPENDENCIES=/home/bam/worktrees/capmig/verification/wave3-base \
      bash /tmp/capmig-run-lane /home/bam/worktrees/capmig/T4 robot_skills tests/test_claw_cycle.py

Hold twenty real open/close pairs on the MuJoCo claw, the exact counts of
hidden dropped host replies and attempted exchanges, and a byte-stable plan.
The simulator still executes every write while a dropped reply delivers the
last genuine sample. Only the test sees the physical angle and drop schedule.
Thermal behavior, drift over long soaks, and real transport recovery are
outside this test.
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import json
from dataclasses import replace

import pytest

from purity import names_in
from twins import copy_for, open_twin


CYCLES = 20
TWIN = pytest.mark.skipif(importlib.util.find_spec("mujoco") is None, reason="MuJoCo claw twin is unavailable")


def acceptance_plan():
    """Use the same nominal joint copy in both dispatcher byte-check processes."""
    from robot_skills.skills.pick_place.claw.cycle import claw_cycle_sequence

    description, config = copy_for("claw")
    return claw_cycle_sequence(description, config, CYCLES), description


def _targets(sequence, joint):
    from robot_msgs.control.primitives import Command

    return tuple(
        command.position
        for step in sequence.primitives if isinstance(step, Command)
        for command in step.commands if command.joint == joint and command.mode == "position"
    )


def test_claw_plan_is_pure_and_has_exactly_twenty_pairs():
    from robot_msgs.control import JointCommandSequence
    from robot_skills.skills.pick_place.claw import cycle as claw_cycle

    source = inspect.getsource(claw_cycle)
    assert names_in(source) == ([], [])
    for statement in ast.parse(source).body:
        if isinstance(statement, ast.ImportFrom):
            assert (statement.module or "").partition(".")[0] != "robot_msgs"
        elif isinstance(statement, ast.Import):
            assert all(alias.name.partition(".")[0] != "robot_msgs" for alias in statement.names)

    sequence, description = acceptance_plan()
    again, _ = acceptance_plan()
    assert isinstance(sequence, JointCommandSequence)
    assert json.dumps(sequence.to_dict(), separators=(",", ":")) == json.dumps(again.to_dict(), separators=(",", ":"))
    joint, = sequence.joints
    assert joint in description.joints
    targets = _targets(sequence, joint)
    assert len(targets) == 2 * CYCLES
    assert targets[0] != targets[1]
    assert targets == targets[:2] * CYCLES


class _DroppedClawReplies:
    """Remove acquisitions at the simulator transport boundary, retaining their real physics."""

    simulated = True

    def __init__(self, inner, drop_attempts):
        self._inner = inner
        self._drop_attempts = drop_attempts
        self._last_reply = None
        self.joint_names = inner.joint_names
        self.period_s = inner.period_s
        self.attempts = 0
        self.dropped = set()
        self.angles = []

    def write(self, command, defines):
        self.attempts += 1
        self._inner.write(command, defines)

    def read(self):
        acquisition = self._inner.read()
        self.angles.append(acquisition.truth.position[0])
        if self.attempts in self._drop_attempts:
            # WHY return the previous real acquisition: this API requires a ServoState.
            # A cached reply leaves both acquisition time and sequence number stale.
            self.dropped.add(self.attempts)
        else:
            self._last_reply = acquisition.replace(truth=None)
        return self._last_reply


def _run(sequence, drop_attempts):
    from robot_msgs.control import run_sequence
    from sim2real.hardware import ClawWorld

    joint, = sequence.joints
    first, second, *_ = _targets(sequence, joint)
    world = ClawWorld()
    # Start opposite the plan's first move so both strokes of every pair are exercised.
    if first > second:
        world = replace(world, start_rad=world.closed_stop_rad)
    with open_twin("claw", world) as claw:
        wrapper = _DroppedClawReplies(claw, drop_attempts)
        run = run_sequence(wrapper, sequence)
    assert run.status == "done", run.result
    assert wrapper.dropped == drop_attempts
    return run, wrapper


def _assert_physical_pairs(sequence, angles, expected):
    joint, = sequence.joints
    first, second, *_ = _targets(sequence, joint)
    lower, upper = sorted((first, second))
    margin = (upper - lower) / 10
    previous = "open" if first < second else "close"
    strokes = []
    for angle in angles:
        side = previous
        if angle <= lower + margin:
            side = "close"
        elif angle >= upper - margin:
            side = "open"
        if side != previous:
            strokes.append(side)
            previous = side
    pair = ("close", "open") if first < second else ("open", "close")
    assert tuple(strokes) == pair * expected, f"physical strokes: {len(strokes)}, expected {2 * expected}"


@TWIN
@pytest.mark.parametrize("losses", [frozenset(), frozenset({14, 15, 79}),
                                   frozenset((*range(27, 43), 103, 151))],
                         ids=["healthy", "isolated-and-paired", "burst-and-isolated"])
def test_claw_soak_counts_exact_hidden_dropped_exchanges(losses):
    from robot_models.results import StopRate
    from robot_skills.skills.pick_place.claw.cycle import identify_bus_stops

    sequence, description = acceptance_plan()
    run, wrapper = _run(sequence, losses)
    _assert_physical_pairs(sequence, wrapper.angles, CYCLES)
    assert all(state.truth is None for state in run.states)
    result = identify_bus_stops(description, run)
    assert isinstance(result, StopRate)
    print(f"claw: {CYCLES} physical pairs, {wrapper.attempts} attempted exchanges, "
          f"hidden stops {len(losses)}, reported {result.stops}, error {result.stops - len(losses):+d}")
    assert result.stops == len(losses)
    assert result.exchanges == wrapper.attempts
    assert result.rate == pytest.approx(len(losses) / wrapper.attempts)


@TWIN
def test_omitting_a_pair_fails_the_same_physical_ruler():
    from robot_skills.skills.pick_place.claw.cycle import claw_cycle_sequence

    description, config = copy_for("claw")
    mutant = claw_cycle_sequence(description, config, CYCLES - 1)
    _, wrapper = _run(mutant, frozenset())
    _assert_physical_pairs(mutant, wrapper.angles, CYCLES - 1)
    with pytest.raises(AssertionError, match="physical strokes"):
        _assert_physical_pairs(mutant, wrapper.angles, CYCLES)
    print("missing-pair mutation: 38 physical strokes vs 40 required")
