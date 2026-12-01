"""Freeze the P8 free-leg timing gate on stock joint trajectories.

Run with the environment documented in tests/twins.py:

    BAM_LANE_NO_DEVICES=1 CAPMIG_DEPENDENCIES=/home/bam/worktrees/capmig/verification/wave3-base bash /tmp/capmig-run-lane /home/bam/worktrees/capmig/P8 robot_skills tests/test_retime.py

The start, a non-collinear free waypoint and each leg's destination stay fixed.
The same limit oracle rejects a speed-up that keeps the route but exceeds the
bounds. Two separately reset five-bar twins score the physical endpoint with
the same hidden nonnominal payload, absent from the transform's inputs.
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import json

import numpy as np
import pytest

from purity import names_in
from robot_msgs.control import JointCommandSequence, helpers, run_sequence
from robot_msgs.control.primitives import Command, Condition, FailWhen, InCollision
from robot_msgs.trajectory import JointLimits, JointTrajectory, joint_limit_violations
from twins import copy_for, open_twin


def _bytes(msg):
    return json.dumps(msg.to_dict(), separators=(",", ":")).encode()


def _stop_to_stop(waypoints, durations, names):
    """Sample a smooth, deliberately slow clock through the fixture's exact poses."""
    times, positions, velocities, accelerations = [], [], [], []
    elapsed = 0.0
    for index, (start, end, duration) in enumerate(zip(waypoints[:-1], waypoints[1:], durations, strict=True)):
        fraction = np.linspace(0.0, 1.0, round(duration / 0.02) + 1)
        first = 1 if index else 0
        displacement = end - start
        progress = fraction**3 * (10 - 15 * fraction + 6 * fraction**2)
        speed = 30 * fraction**2 * (1 - fraction)**2 / duration
        acceleration = 60 * fraction * (1 - fraction) * (1 - 2 * fraction) / duration**2
        positions.extend((start + progress[:, None] * displacement)[first:])
        velocities.extend((speed[:, None] * displacement)[first:])
        accelerations.extend((acceleration[:, None] * displacement)[first:])
        times.extend((elapsed + fraction * duration)[first:])
        elapsed += duration
    return JointTrajectory(joint_names=names, t=times, positions=positions,
                           velocities=velocities, accelerations=accelerations)


def _pilot_case(contact_path="fail"):
    description, config = copy_for("fivebar")
    names = config.joints.names
    start = np.array([config["ready_to_pick"].position_of(name) for name in names])
    # WHY the corner: matching just the endpoints would let a shortcut pass.
    offsets_deg = np.array([[0] * 6, [7, 0, 0, 0, 0, 0], [7, 0, 0, 6, 0, 0],
                            [10, 0, 0, 6, 0, 0], [15, 0, 0, 2, 0, 0]])
    waypoints = start + np.deg2rad(offsets_deg)
    tapes = tuple(_stop_to_stop(waypoints[indices], durations, names) for indices, durations in (
        (slice(0, 3), (3.0, 3.0)), (slice(2, 4), (2.4,)), (slice(3, 5), (3.0,)),
    ))
    limits = JointLimits(joint_names=names, min_position=waypoints.min(axis=0) - 0.04,
                         max_position=waypoints.max(axis=0) + 0.04,
                         max_velocity=[0.55, 0.42, 0.65, 0.45, 0.6, 0.5],
                         max_acceleration=[1.0, 1.2, 1.4, 1.15, 1.0, 1.05],
                         max_jerk=[4.6, 5.0, 6.0, 4.7, 4.5, 4.8], max_effort=[8.0] * len(names))
    # The loaded stock board has 4.9° of steady shoulder sag at this stance.
    # Both runs keep the same FollowEnded tolerance. The endpoint oracle checks
    # equivalence on all axes and target error on the axes the route moves.
    completion = dict(max_effort=8.0, tolerance=np.deg2rad(5.5))
    before = helpers.follow(tapes[0], **completion, name="transfer with corner")
    guarded = helpers.follow(tapes[1], **completion, name="guarded approach")
    contact = InCollision(joint="revolute_3", effort=4.5)
    if contact_path == "fail":
        guarded[1] = guarded[1].replace(fail=(FailWhen(predicate=contact, reason="obstacle on approach"),))
    else:
        guarded[1] = guarded[1].replace(until=(*guarded[1].until, contact), mode="any")
    after = helpers.follow(tapes[2], **completion, name="clear retreat")
    plan = JointCommandSequence(joint_names=names, steps=(*before, *guarded, *after, *helpers.wait(1.0)),
                                name="pick legs timing fixture", guard_policy="abort")
    return description, plan, limits, (waypoints[:3], waypoints[2:4], waypoints[3:])


def _retime(description, plan, limits):
    from robot_skills.skills.transforms.retime import retime

    return retime(description, plan, limits)


def acceptance_plan():
    """Inputs used by the migration's two-process replay check."""
    description, plan, limits, _ = _pilot_case()
    return _retime(description, plan, limits), description


def _follow_legs(plan):
    legs = []
    for primitive in plan.primitives:
        if isinstance(primitive, Command) and any(command.mode == "follow" for command in primitive.commands):
            legs.append([primitive])
        elif isinstance(primitive, Command):
            legs.append([])
        elif legs and legs[-1]:
            legs[-1].append(primitive)
    return tuple(tuple(leg) for leg in legs if leg)


def _positions_on_common_clock(command, names):
    drives = {drive.joint: drive.trajectory.joint(drive.joint) for drive in command.commands if drive.mode == "follow"}
    assert set(drives) == set(names)
    times = np.unique(np.concatenate([tape.t for tape in drives.values()]))
    columns = [drives[name].resample(times, extrapolate="clamp").positions[:, 0] for name in names]
    return JointTrajectory(joint_names=names, t=times, positions=np.column_stack(columns))


def _assert_within_limits(command, limits):
    ratios = []
    for drive in command.commands:
        assert drive.mode == "follow"
        tape = drive.trajectory.joint(drive.joint)
        joint_limits = limits.select(tape.joint_names)
        assert drive.max_effort is not None and drive.max_effort <= joint_limits.max_effort[0]
        measured = tape.with_derivatives(overwrite=True)
        # WHY also derive rates from positions: old or zeroed derivative fields
        # must not hide a changed clock from the stock limit checker.
        for sample in (tape, measured):
            for field in (sample.t, sample.positions, sample.velocities, sample.accelerations, sample.effort):
                assert field is None or np.isfinite(field).all()
            violations = joint_limit_violations(sample, joint_limits)
            assert not violations, f"motion limit exceeded: {', '.join(map(str, violations))}"
        jerk = np.gradient(measured.accelerations, measured.t, axis=0)
        ratios.append((np.abs(measured.velocities).max() / joint_limits.max_velocity[0],
                       np.abs(measured.accelerations).max() / joint_limits.max_acceleration[0],
                       np.abs(jerk).max() / joint_limits.max_jerk[0]))
    return np.max(ratios, axis=0)


def _assert_visits(positions, waypoint_rows):
    np.testing.assert_allclose(positions[[0, -1]], waypoint_rows[[0, -1]], rtol=0, atol=1e-10)
    previous = -1
    for waypoint in waypoint_rows:
        hits = np.flatnonzero(np.all(np.isclose(positions, waypoint, rtol=0, atol=1e-10), axis=1))
        following = hits[hits > previous]
        assert following.size, f"retimed path skipped or reordered waypoint {np.degrees(waypoint)}°"
        previous = following[0]


def _sections(plan):
    legs = _follow_legs(plan)
    guarded_indices = [index for index, leg in enumerate(legs) if any(
        isinstance(step, Condition) and any(isinstance(predicate, InCollision) for predicate in (
            *step.until, *(check.predicate for check in step.fail),
        )) for step in leg
    )]
    assert len(guarded_indices) == 1
    guard = guarded_indices[0]
    return legs[:guard], (legs[guard],), legs[guard + 1:]


def _assert_transform(original, transformed, limits, waypoints):
    assert isinstance(transformed, JointCommandSequence)
    original_sections, new_sections = _sections(original), _sections(transformed)
    assert tuple(map(_bytes, new_sections[1][0])) == tuple(map(_bytes, original_sections[1][0]))
    durations = []
    for index, (old, new, poses) in enumerate(zip(original_sections, new_sections, waypoints, strict=True)):
        assert new
        old_tapes = [_positions_on_common_clock(leg[0], limits.joint_names) for leg in old]
        new_tapes = [_positions_on_common_clock(leg[0], limits.joint_names) for leg in new]
        for left, right in zip(new_tapes[:-1], new_tapes[1:], strict=True):
            np.testing.assert_allclose(left.positions[-1], right.positions[0], rtol=0, atol=1e-10)
        _assert_visits(np.concatenate([tape.positions for tape in new_tapes]), poses)
        peaks = np.max([_assert_within_limits(leg[0], limits) for leg in new], axis=0)
        old_duration = sum(tape.end_time for tape in old_tapes)
        new_duration = sum(tape.end_time for tape in new_tapes)
        durations.append((old_duration, new_duration))
        print(f"leg {index + 1}: {old_duration:.4f} s → {new_duration:.4f} s, "
              f"velocity/acceleration/jerk shares {peaks}")
    assert any(new < old for old, new in durations)


@pytest.mark.parametrize("contact_path", ["fail", "until"])
def test_retime_preserves_waypoints_limits_and_contact_steps(contact_path):
    description, original, limits, waypoints = _pilot_case(contact_path)
    before = _bytes(original)
    transformed = _retime(description, original, limits)
    _assert_transform(original, transformed, limits, waypoints)
    assert _bytes(original) == before


def test_retime_is_pure_and_repeatable():
    from robot_skills.skills.transforms.retime import retime

    source = inspect.getsource(inspect.getmodule(retime))
    assert names_in(source) == ([], [])
    for node in ast.parse(source).body:
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "robot_msgs"
        elif isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] != "robot_msgs" for alias in node.names)
    first, _ = acceptance_plan()
    second, _ = acceptance_plan()
    assert _bytes(first) == _bytes(second)


def test_overclock_mutation_keeps_waypoints_but_fails_the_same_limit_gate():
    _, original, limits, waypoints = _pilot_case()
    first = _follow_legs(original)[0][0]
    mutant = first.replace(commands=tuple(drive.replace(trajectory=drive.trajectory.time_scaled(0.05))
                                          for drive in first.commands))
    _assert_visits(_positions_on_common_clock(mutant, limits.joint_names).positions, waypoints[0])
    with pytest.raises(AssertionError, match="motion limit exceeded") as violation:
        _assert_within_limits(mutant, limits)
    print(str(violation.value).splitlines()[0])


twin = pytest.mark.skipif(
    any(importlib.util.find_spec(module) is None for module in ("mujoco", "robot_controllers", "bam_rack_twin")),
    reason="the five-bar twin requires the Wave 2 device-free runtime",
)


@twin
def test_retimed_fivebar_reaches_the_same_physical_endpoint():
    from sim2real.hardware import FivebarWorld
    from sim2real.hardware.fivebar_twin import BAM_JOINT_ROLES

    description, original, limits, waypoints = _pilot_case()
    transformed = _retime(description, original, limits)
    start = dict(zip((BAM_JOINT_ROLES[name] for name in limits.joint_names), waypoints[0][0], strict=True))
    world = FivebarWorld(start_q=start, payload_kg=0.18, seed=731)
    endpoints, tool_centers = [], []
    for plan in (original, transformed):
        with open_twin("fivebar", world) as hardware:
            run = run_sequence(hardware, plan)
        assert run.status == "done", run.result
        truth = run.states[-1].truth
        assert truth is not None and set(truth.name) == set(limits.joint_names)
        by_joint = dict(zip(truth.name, truth.position, strict=True))
        endpoints.append(np.array([by_joint[name] for name in limits.joint_names]))
        tool_centers.append(np.array([truth.meta[f"tool_{axis}_m"] for axis in "xyz"]))
    endpoint_delta_deg = np.degrees(np.max(np.abs(endpoints[1] - endpoints[0])))
    tool_delta_mm = 1000 * np.linalg.norm(tool_centers[1] - tool_centers[0])
    moved = np.abs(waypoints[-1][-1] - waypoints[0][0]) > 0.0
    endpoint_error_deg = np.degrees(np.max(np.abs(endpoints[1][moved] - waypoints[-1][-1][moved])))
    print(f"five-bar physical endpoint delta {endpoint_delta_deg:.6f}° and {tool_delta_mm:.6f} mm, "
          f"moved-axis target error {endpoint_error_deg:.6f}°")
    assert endpoint_delta_deg <= 0.15
    assert tool_delta_mm <= 1.0
    assert endpoint_error_deg <= 1.0
