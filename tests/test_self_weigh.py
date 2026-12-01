"""Device-free self-weighing on the stock UR5e.

    export BAM_LANE_NO_DEVICES=1
    CAPMIG_DEPENDENCIES=/home/bam/worktrees/capmig/verification/wave3-base bash /tmp/capmig-run-lane /home/bam/worktrees/capmig/P6 robot_skills tests/test_self_weigh.py

The skill sees the nominal arm, geometry of the tool attachment and two named
joint poses. The same plan runs on empty and loaded copies of the arm. Payload
mass is private to each twin and acquisition truth is removed before fitting.
The two-leg mutation keeps one measured traverse from each recording.
"""

from __future__ import annotations

import ast
import importlib.util
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest

from purity import names_in
from twins import copy_for, open_twin


SHOULDER = "shoulder_lift_joint"
TOLERANCE = 0.10
TWIN = pytest.mark.skipif(
    any(importlib.util.find_spec(name) is None for name in ("mujoco", "robot_controllers", "bam_cad_descriptions")),
    reason="the stock UR5e twin requires the runtime documented in twins.py",
)


@dataclass(frozen=True)
class _WeighDescription:
    """Nominal robot description with the application's payload attachment FK.

    `tool_position` maps named encoder angles to the attachment point in base
    coordinates, metres. The function has no access to the running simulator.
    """

    robot: object

    def __getattr__(self, name):
        return getattr(self.robot, name)

    def tool_position(self, position):
        from robot_controllers.bench.ur5e import UR5E_JOINTS, tool_position

        return tool_position([position[joint] for joint in UR5E_JOINTS])


def _copy():
    from robot_controllers.bench.ur5e import UR5E_HOME_Q, UR5E_JOINTS
    from robot_msgs.manipulation import NamedPose

    description, config = copy_for("ur5e")
    centre = dict(zip(UR5E_JOINTS, UR5E_HOME_Q, strict=True))
    endpoints = {}
    for name, offset in (("weigh_low", -0.23), ("weigh_high", 0.23)):
        positions = {**centre, SHOULDER: centre[SHOULDER] + offset}
        endpoints[name] = NamedPose(name=name, group="arm", joint_names=config.joints.names,
                                    positions=[positions[joint] for joint in config.joints.names])
    return _WeighDescription(description), config.with_components(**endpoints)


def acceptance_plan():
    """The fixed nominal input for the dispatcher's separate-process check."""
    from robot_skills.skills.system_id.self_weigh import weigh_sequence

    description, config = _copy()
    return weigh_sequence(description, config), description


def test_weigh_plan_is_pure_and_byte_identical():
    from robot_msgs.control import JointCommandSequence
    from robot_skills.skills.system_id import self_weigh

    source = Path(self_weigh.__file__).read_text()
    assert names_in(source) == ([], [])
    for node in ast.parse(source).body:
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").partition(".")[0] != "robot_msgs"
        if isinstance(node, ast.Import):
            assert all(alias.name.partition(".")[0] != "robot_msgs" for alias in node.names)

    first, _ = acceptance_plan()
    second, _ = acceptance_plan()
    assert isinstance(first, JointCommandSequence)
    assert json.dumps(first.to_dict(), separators=(",", ":")) == json.dumps(second.to_dict(), separators=(",", ":"))


def _record(sequence, config, mass_kg):
    from robot_msgs.control import run_sequence
    from sim2real.hardware import Ur5eWorld

    start = config.components["weigh_low"]
    positions = dict(zip(start.joint_names, start.positions, strict=True))
    with open_twin("ur5e", Ur5eWorld(start_q=positions, payload_kg=mass_kg)) as hw:
        run = run_sequence(hw, sequence)
    assert run.status == "done", run.result
    assert all(state.truth is not None for state in run.states)
    # WHY remove truth: the fit should work on the same readings a board can supply.
    return replace(run, states=[state.replace(truth=None) for state in run.states])


def _legs(run, config):
    low = config.components["weigh_low"].position_of(SHOULDER)
    high = config.components["weigh_high"].position_of(SHOULDER)
    span = high - low
    inner_low, inner_high = low + span / 4, high - span / 4
    positions = np.array([state.joint_state().position_of(SHOULDER) for state in run.states])
    above_low = np.flatnonzero(positions >= inner_low)
    above_high = np.flatnonzero(positions >= inner_high)
    assert len(above_high), "loaded and empty runs must traverse the planned central window"
    indices = above_low[0], above_high[0], above_high[-1], above_low[-1]
    assert 0 <= indices[0] < indices[1] <= indices[2] < indices[3] < len(run.states) - 1, (
        "the run must traverse both directions over the same angles"
    )
    return run.states[indices[0]:indices[1] + 1], run.states[indices[2]:indices[3] + 1]


def _retain_leg(run, states):
    start, end = states[0].header.stamp, states[-1].header.stamp
    records = {tag: tuple(row for row in rows if start <= row[0] <= end)
               for tag, rows in run.result.records.items()}
    result = replace(run.result, records={tag: rows for tag, rows in records.items() if rows})
    active = [label for stamp, label in run.steps if stamp <= start]
    steps = [(start, active[-1])] if active else []
    steps.extend((stamp, label) for stamp, label in run.steps if start < stamp <= end)
    return replace(run, states=states, result=result, steps=steps)


def _single_pair_mass(description, empty_down, held_up, config):
    """Independent two-leg reduction at matched measured shoulder angles."""
    def ordered(states):
        joint = states[0].name.index(SHOULDER)
        position = np.array([state.position[joint] for state in states])
        order = np.argsort(position)
        return position[order], np.array([state.effort[joint] for state in states])[order]

    empty_position, empty_torque = ordered(empty_down)
    held_position, held_torque = ordered(held_up)
    lower = max(empty_position[0], held_position[0])
    upper = min(empty_position[-1], held_position[-1])
    assert lower < upper
    angles = np.linspace(lower, upper, 40)
    pose = config.components["weigh_low"]
    joints = dict(zip(pose.joint_names, pose.positions, strict=True))
    height_slope = np.array([
        (description.tool_position({**joints, SHOULDER: angle + 1e-4})[2]
         - description.tool_position({**joints, SHOULDER: angle - 1e-4})[2]) / 2e-4
        for angle in angles
    ])
    gravity_per_kg = 9.80665 * height_slope
    difference = np.interp(angles, held_position, held_torque) - np.interp(angles, empty_position, empty_torque)
    return float(np.dot(gravity_per_kg, difference) / np.dot(gravity_per_kg, gravity_per_kg))


@TWIN
@pytest.mark.parametrize("hidden_mass_kg", [0.37, 0.83], ids=["lighter", "heavier"])
def test_four_legs_recover_hidden_payload_and_two_do_not(hidden_mass_kg):
    from robot_models.results import PayloadMass
    from robot_skills.skills.system_id.self_weigh import identify_payload, weigh_sequence

    description, config = _copy()
    sequence = weigh_sequence(description, config)
    empty = _record(sequence, config, 0.0)
    held = _record(sequence, config, hidden_mass_kg)
    _, empty_down = _legs(empty, config)
    held_up, _ = _legs(held, config)

    result = identify_payload(description, empty, held)
    assert isinstance(result, PayloadMass) and result.ok and result.mass_kg is not None, result
    error = abs(result.mass_kg - hidden_mass_kg) / hidden_mass_kg
    print(f"hidden {hidden_mass_kg:.5f} kg, four-leg fit {result.mass_kg:.5f} kg, error {error:.2%}")
    assert error <= TOLERANCE

    # WHY use opposing directions: one empty down and one held up retain the
    # direction-odd Coulomb term that cancels within each full pair.
    two_leg_mass = _single_pair_mass(description, empty_down, held_up, config)
    two_leg_error = abs(two_leg_mass - hidden_mass_kg) / hidden_mass_kg
    mutant = identify_payload(description, _retain_leg(empty, empty_down), _retain_leg(held, held_up))
    print(f"opposite-direction two-leg mutation {two_leg_mass:.5f} kg, error {two_leg_error:.2%}; fit {mutant}")
    assert two_leg_error > TOLERANCE
    assert isinstance(mutant, PayloadMass)
    if mutant.ok:
        assert mutant.mass_kg is not None
        assert abs(mutant.mass_kg - hidden_mass_kg) / hidden_mass_kg > TOLERANCE
