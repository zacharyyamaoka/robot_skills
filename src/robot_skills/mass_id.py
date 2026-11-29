"""Identify link masses from paired slow sweeps through nominal poses.

The description supplies `nominal_masses_kg` and `gravity_terms(positions)`.
The latter returns the fixed gravity torque and one torque-per-kg column for
each nominal mass, in mapping order. Columns and positions are in the
description's `mass_joint_names` order (or its joint-limit order).
"""

from __future__ import annotations

import math


_DITHER_RAD = math.radians(2.0)
_SWEEP_SECONDS = 1.65
_TRAVERSE_SECONDS = 1.27
_APPROACH_SPEED = 0.45
_APPROACH_SECONDS = 1.2
_MIN_SWEEP_VELOCITY = 0.005
_SWEEP_LABEL = "mass sweep"


def _joint_names(rd):
    names = getattr(rd, "mass_joint_names", None)
    return tuple(rd.joint_limits().joint_names if names is None else names)


def mass_id_sequence(rd, config, poses):
    """Plan a small out-and-back dither about each supplied joint pose."""
    import numpy as np
    from robot_msgs.control import JointCommand, JointCommandSequence
    from robot_msgs.control.primitives import Command, Delay

    joints = _joint_names(rd)
    if not joints or not set(joints).issubset(config.joints.names):
        raise ValueError("mass identification needs configured drives for the description's gravity joints")
    limits = rd.joint_limits().select(joints)
    caps = limits.max_effort
    if caps is None or not np.all(np.isfinite(caps) & (caps > 0)):
        raise ValueError("mass identification needs finite positive joint effort limits")
    masses = np.asarray(tuple(rd.nominal_masses_kg.values()), dtype=float)
    if not len(masses) or not np.all(np.isfinite(masses) & (masses > 0)):
        raise ValueError("mass identification needs positive nominal masses")
    velocity_caps = limits.max_velocity if limits.max_velocity is not None else np.full(len(joints), np.inf)
    if np.any(velocity_caps <= 0):
        raise ValueError("mass identification needs movable gravity joints")
    low = limits.min_position if limits.min_position is not None else np.full(len(joints), -np.inf)
    high = limits.max_position if limits.max_position is not None else np.full(len(joints), np.inf)

    # WHY use the effort scale to set the probe gains: a small wrist should
    # track gently while heavier links need stiffness to reverse through stiction.
    stiffness = np.maximum(4.0 * caps, 25.0)
    damping = np.maximum(0.2 * caps, 1.0)
    approach_speed = np.minimum(_APPROACH_SPEED, velocity_caps)
    steps = []

    def move(target, speed):
        fixed, columns = rd.gravity_terms(target)
        feedforward = np.asarray(fixed) + np.asarray(columns) @ masses
        if np.any(np.abs(feedforward) >= caps):
            raise ValueError("nominal gravity leaves no effort margin for the dither")
        return Command(tuple(
            JointCommand.to(joint, float(angle), speed=float(rate), max_effort=float(cap),
                            stiffness=float(kp), damping=float(kd), feedforward_effort=float(ff))
            for joint, angle, rate, cap, kp, kd, ff in zip(
                joints, target, speed, caps, stiffness, damping, feedforward, strict=True
            )
        ))

    for index, pose in enumerate(poses):
        center = np.asarray(pose, dtype=float)
        if center.shape != (len(joints),) or not np.all(np.isfinite(center)):
            raise ValueError(f"mass identification pose {index} must give one finite position per gravity joint")
        if np.any((center < low) | (center > high)):
            raise ValueError(f"mass identification pose {index} exceeds a joint position limit")
        room = np.minimum(center - low, high - center)
        extent = np.minimum(np.minimum(_DITHER_RAD, room), velocity_caps * _TRAVERSE_SECONDS / 2)
        _, up_columns = rd.gravity_terms(center + extent)
        _, down_columns = rd.gravity_terms(center - extent)
        # A joint with no mass sensitivity may still matter to gravity on other
        # joints. Hold it at the caller's pose and use its measured position.
        # Check both ends so a zero crossing at the center still gets a sweep.
        active = np.any((np.asarray(up_columns) != 0.0) | (np.asarray(down_columns) != 0.0), axis=1)
        offset = np.where(active, extent, 0.0)
        speed = np.where(offset > 0, 2 * offset / _TRAVERSE_SECONDS, approach_speed)
        steps.extend((move(center - offset, approach_speed), Delay(_APPROACH_SECONDS, name=f"mass approach {index}"),
                      move(center + offset, speed), Delay(_SWEEP_SECONDS, name=f"{_SWEEP_LABEL} up {index}"),
                      move(center - offset, speed), Delay(_SWEEP_SECONDS, name=f"{_SWEEP_LABEL} down {index}")))
    if not steps:
        raise ValueError("mass identification needs at least one pose")
    return JointCommandSequence(name="identify link masses", joint_names=joints, steps=tuple(steps))


def _sweep_windows(run):
    windows = {}
    for start, label in run.steps:
        if label.startswith(_SWEEP_LABEL + " ") and len(parts := label.split()) == 4:
            _, _, direction, index = parts
            windows.setdefault(index, {})[direction] = start
    return windows.values()


def _direction_mean(rd, samples, indices, start, direction):
    import numpy as np

    # WHY use the middle of the sweep: discard the drive's reversal transient
    # and the leg's stopped tail. Actual signed velocity confirms that it moved.
    rows = []
    for state in samples:
        if not start + 0.45 < state.header.stamp < start + 1.03 or state.effort is None or state.velocity is None:
            continue
        position, velocity, effort = (getattr(state, field)[indices] for field in ("position", "velocity", "effort"))
        if not np.all(np.isfinite(position)):
            continue
        fixed, columns = rd.gravity_terms(position)
        target = effort - fixed
        valid = (np.isfinite(target) & np.all(np.isfinite(columns), axis=1)
                 & (direction * velocity > _MIN_SWEEP_VELOCITY))
        rows.append((columns, target, valid))
    if not rows:
        return None
    columns, targets, masks = map(np.asarray, zip(*rows, strict=True))
    counts = masks.sum(axis=0)
    divider = np.maximum(counts, 1)
    return (np.where(masks[:, :, None], columns, 0).sum(axis=0) / divider[:, None],
            np.where(masks, targets, 0).sum(axis=0) / divider, counts > 0)


def identify_masses(rd, runs):
    """Fit gravity from equally weighted directions; return only identifiable masses."""
    import numpy as np
    from robot_models.results import MassParameters

    keys = tuple(rd.nominal_masses_kg)
    joints = _joint_names(rd)
    matrix, targets = [], []
    for run in runs:
        if run.status != "done" or not run.states:
            continue
        order = run.states[0].name
        if not set(joints).issubset(order):
            continue
        indices = [order.index(joint) for joint in joints]
        samples = [state for state in run.states if state.name == order and not state.faulted]
        for pair in _sweep_windows(run):
            if "up" not in pair or "down" not in pair:
                continue
            up = _direction_mean(rd, samples, indices, pair["up"], 1)
            down = _direction_mean(rd, samples, indices, pair["down"], -1)
            if up is None or down is None:
                continue
            admissible = up[2] & down[2]
            # WHY average the two measured regressors as well as efforts:
            # Coulomb friction is odd in velocity, but the two arcs may sag differently.
            if admissible.any():
                matrix.append((0.5 * (up[0] + down[0]))[admissible])
                targets.append((0.5 * (up[1] + down[1]))[admissible])
    if not matrix:
        return MassParameters(detail="no completed sweeps with motion in both directions", missing=keys)

    basis = np.concatenate(matrix)
    target = np.concatenate(targets)
    nominal = np.asarray(tuple(rd.nominal_masses_kg.values()), dtype=float)
    # In a rank-deficient fit, only report a mass if no null-space direction
    # can change it. Nominal masses only scale the condition of the columns.
    design = basis * nominal
    left, singular, right = np.linalg.svd(design, full_matrices=len(target) < len(keys))
    tolerance = np.finfo(float).eps * max(design.shape) * singular[0]
    rank = int(np.count_nonzero(singular > tolerance))
    scaled = right[:rank].T @ ((left[:, :rank].T @ target) / singular[:rank])
    observable = np.linalg.norm(right[rank:], axis=0) < math.sqrt(np.finfo(float).eps)
    masses = {
        key: float(value)
        for key, value, observed in zip(keys, nominal * scaled, observable, strict=True)
        if observed and math.isfinite(value) and value > 0
    }
    missing = tuple(key for key in keys if key not in masses)
    return MassParameters(ok=bool(masses), masses_kg=masses, missing=missing,
                          detail="some masses need more evidence" if missing else "all masses fitted",
                          evidence={"paired_sweeps": len(matrix), "rows": len(target), "rank": rank,
                                    "rms_effort_error": float(np.sqrt(np.mean((design @ scaled - target) ** 2)))})


__all__ = ["identify_masses", "mass_id_sequence"]
