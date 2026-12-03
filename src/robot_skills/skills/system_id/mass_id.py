"""Identify link masses (and, where the description can say where they sit, centres of mass) from paired slow sweeps through nominal
poses.

The description supplies `nominal_masses_kg` and `gravity_terms(positions)`.
The latter returns the fixed gravity torque and one torque-per-kg column for
each nominal mass, in mapping order. Columns and positions are in the
description's `mass_joint_names` order (or its joint-limit order).

The first-moment seam (optional; ladder step 4 of "Identifying the Arm's Dynamics", 2026-12-02: masses AND centres of mass): a
description that also supplies

    gravity_parameters: {body: (m kg, hx, hy, hz kg.m)}   # the CAD prior; h = m c, the first moment in the body's own frame
    gravity_regressor(positions) -> (fixed, columns)       # holding torque = fixed + columns @ theta, per body (m, hx, hy, hz)

is fitted in every body's mass and first moment. WHY: gravity is linear in each body's (m, m c), so a body whose centre of mass moved is
still a least-squares fit, where the mass-only columns at the CAD centres of mass cannot represent it (on bam_fb_v2's measured 15c
masses the best three-mass fit misses by > 2 % with l1 3.56 kg and c2 negative). Not every one of those parameters is visible to a few
poses' gravity, so the fit is a ridge toward the CAD prior (the prior art: bam_ws bam_pid_tunning docs/mass_refit, which made the 15c
file the same way, "30 % mass, 20 mm COM"), and each mass says whether the runs identified it or the prior holds it
(`evidence["mass_source"]`).

`predict_gravity(rd, estimate, positions)` turns either fit back into holding torque.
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

# The ridge prior around the CAD (mass_refit's numbers, which made the 15c file): a body's mass within 30 % of its CAD mass, its centre
# of mass within 20 mm of the CAD's on each axis (a body lighter than 0.05 kg may move its first moment as much as a 0.05 kg one).
_MASS_PRIOR_FRACTION = 0.3
_COM_PRIOR_M = 0.02
_MOMENT_PRIOR_MIN_KG = 0.05
# Row weights: a first pass at 1 % of each joint's torque cap (the planner sizes its gains on the same scale), then each joint's own
# scatter about that fit, never below 0.1 % of its cap (the board's torque is no truer than that).
_ROW_SIGMA_CAP_FRACTION = 0.01
_ROW_SIGMA_FLOOR_CAP_FRACTION = 0.001
# A parameter is "data" when the runs shrink its prior standard deviation to at most half (posterior / prior <= 0.5: the rows carry at
# least three times the prior's information about it); otherwise the CAD prior anchors it: "prior".
_DATA_RATIO = 0.5


def _joint_names(rd):
    names = getattr(rd, "mass_joint_names", None)
    return tuple(rd.joint_limits().joint_names if names is None else names)


def _first_moment_seam(rd):
    """(parameters {body: (m, hx, hy, hz)}, regressor) when the description has the first-moment seam, else None."""
    parameters = getattr(rd, "gravity_parameters", None)
    regressor = getattr(rd, "gravity_regressor", None)
    if parameters is None or not callable(regressor):
        return None
    return parameters, regressor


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
    seam = _first_moment_seam(rd)
    # WHY the fit's own columns decide which joints sweep: with the first-moment seam a wrist joint sees its bodies' COM offsets that the
    # mass-only columns (all zero there) cannot, and its rows are what identify them
    sensitivity = (lambda q: seam[1](q)[1]) if seam else (lambda q: rd.gravity_terms(q)[1])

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
        up_columns = sensitivity(center + extent)
        down_columns = sensitivity(center - extent)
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


def _direction_mean(terms, samples, indices, start, direction, scale):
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
        fixed, columns = terms(position)
        target = scale * effort - fixed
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


def _paired_rows(terms, joints, runs, scale):
    """Friction-cancelled rows: per completed up / down pair and joint that moved both ways, the two legs' mean columns and mean
    (scaled) effort less the fixed torque, half-summed. Returns (columns, targets, joint index per row, paired sweeps)."""
    import numpy as np

    matrix, targets, rows_joint = [], [], []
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
            up = _direction_mean(terms, samples, indices, pair["up"], 1, scale)
            down = _direction_mean(terms, samples, indices, pair["down"], -1, scale)
            if up is None or down is None:
                continue
            admissible = up[2] & down[2]
            # WHY average the two measured regressors as well as efforts:
            # Coulomb friction is odd in velocity, but the two arcs may sag differently.
            if admissible.any():
                matrix.append((0.5 * (up[0] + down[0]))[admissible])
                targets.append((0.5 * (up[1] + down[1]))[admissible])
                rows_joint.append(np.flatnonzero(admissible))
    return matrix, targets, rows_joint


def _torque_scale(joints, torque_scale):
    """Per joint, true torque / the board's reported torque (CalibrateKt's kt_scale); a joint it does not name reads 1."""
    import numpy as np

    given = dict(torque_scale or {})
    scale = np.array([float(given.get(joint, 1.0)) for joint in joints])
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("a torque scale must be finite and positive")
    return scale


def identify_masses(rd, runs, *, torque_scale=None):
    """Fit gravity from equally weighted directions; return only identifiable masses.

    `torque_scale`: {joint: true torque / the board's reported torque} (CalibrateKt's kt_scale for the drives it identified); the board's
    efforts are multiplied by it before the fit, so the masses are physical. Joints it does not name read 1.

    With the first-moment seam (the module docstring) every body's mass and first moment are fitted by ridge least squares around the
    CAD prior; see `_fit_first_moments` for the rule that labels each mass "data" or "prior". Without it, the mass-only fit: a mass is
    reported only if no null-space direction of the rows can change it.
    """
    joints = _joint_names(rd)
    scale = _torque_scale(joints, torque_scale)
    seam = _first_moment_seam(rd)
    terms = seam[1] if seam else rd.gravity_terms
    matrix, targets, rows_joint = _paired_rows(terms, joints, runs, scale)
    if seam:
        return _fit_first_moments(rd, joints, seam[0], matrix, targets, rows_joint, scale)
    return _fit_masses_only(rd, matrix, targets, scale)


def _fit_masses_only(rd, matrix, targets, scale):
    import numpy as np
    from robot_models.results import MassParameters

    keys = tuple(rd.nominal_masses_kg)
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
    evidence = {"paired_sweeps": len(matrix), "rows": len(target), "rank": rank,
                "rms_effort_error": float(np.sqrt(np.mean((design @ scaled - target) ** 2)))}
    if np.any(scale != 1.0):
        evidence["torque_scale"] = [float(value) for value in scale]
    return MassParameters(ok=bool(masses), masses_kg=masses, missing=missing,
                          detail="some masses need more evidence" if missing else "all masses fitted", evidence=evidence)


def _fit_first_moments(rd, joints, parameters, matrix, targets, rows_joint, scale):
    """Ridge least squares in every body's (m, hx, hy, hz) around the CAD prior.

    The prior: a normal about the CAD values saying "mass within 30 %, centre of mass within 20 mm" (mass_refit's numbers), carried to
    (m, h) through h = m c linearised at the CAD: per body, covariance J diag(sd_m^2, sd_c^2 I) J^T with J = d(m, h) / d(m, c) =
    [[1, 0], [c, m I]], sd_m = 0.3 m and sd_c = 20 mm (x 0.05 kg / m below 0.05 kg). WHY correlated, not mass_refit's independent sd on m
    and on each h (2026-12-02, measured on the measured plant and test_mass_id's two scaled-mass plants): a body's mass error at its CAD
    COM moves h by c dm, which for l2 (COM 18 cm out) is 2-3 independent-prior sds, so the independent prior labelled l2's mass "data"
    at 0.48 / 0.44 kg against true 0.36 / 0.61 (2.4 / 3.3 posterior sds off); with the correlated prior every parameter labelled "data"
    on all three plants sits within 1.2 posterior sds of the truth, and gravity stays within 0.6 %. The rows (one per joint per paired
    sweep) are weighted by 1 / sigma of their joint: first
    1 % of the joint's torque cap, then each joint's own RMS scatter about that first fit (dof-corrected, never below 0.1 % of its cap),
    and the fit is solved again. The posterior covariance is the inverse of the weighted normal matrix plus the prior's precision.

    The data / prior rule (`evidence["mass_source"]`, `evidence["first_moment_source"]`): a parameter is "data" when its posterior
    standard deviation is at most half its prior's (`_DATA_RATIO`: the runs carry at least three times the prior's information about
    it), else "prior": the CAD prior anchors it and the fit leaves it near the CAD. The ratios are `evidence["posterior_over_prior"]`.
    A mass is reported when it comes out finite and positive; a body whose fitted mass does not is missing (a sign-flipped torque
    drives the masses the runs identify negative).
    """
    import numpy as np
    from robot_models.results import MassParameters

    bodies = tuple(parameters)
    prior = np.concatenate([np.asarray(parameters[body], dtype=float).reshape(4) for body in bodies])
    if not matrix:
        return MassParameters(detail="no completed sweeps with motion in both directions", missing=bodies)
    design = np.concatenate(matrix)
    target = np.concatenate(targets)
    joint_of_row = np.concatenate(rows_joint)
    if design.shape[1] != len(prior):
        raise ValueError(f"the gravity regressor gives {design.shape[1]} columns for {len(bodies)} bodies' (m, hx, hy, hz)")
    prior_covariance = np.zeros((len(prior), len(prior)))
    for index in range(len(bodies)):
        mass, moment = prior[4 * index], prior[4 * index + 1: 4 * index + 4]
        if not (math.isfinite(mass) and mass > 0):
            raise ValueError("the first-moment fit needs positive CAD masses for every body")
        jacobian = np.zeros((4, 4))
        jacobian[0, 0], jacobian[1:, 0], jacobian[1:, 1:] = 1.0, moment / mass, mass * np.eye(3)
        com_sd = _COM_PRIOR_M * max(mass, _MOMENT_PRIOR_MIN_KG) / mass
        block = slice(4 * index, 4 * index + 4)
        prior_covariance[block, block] = jacobian @ np.diag([(_MASS_PRIOR_FRACTION * mass) ** 2, *(com_sd ** 2,) * 3]) @ jacobian.T
    prior_precision = np.linalg.inv(prior_covariance)
    prior_sd = np.sqrt(np.diag(prior_covariance))
    caps = _caps(rd, joints)
    sigma_joint = _ROW_SIGMA_CAP_FRACTION * caps
    floor_joint = _ROW_SIGMA_FLOOR_CAP_FRACTION * caps

    def solve(sigma_joint):
        weights = 1.0 / sigma_joint[joint_of_row]
        weighted = design * weights[:, None]
        normal = weighted.T @ weighted + prior_precision
        covariance = np.linalg.inv(normal)
        theta = prior + covariance @ (weighted.T @ ((target - design @ prior) * weights))
        hat = np.trace(weighted @ covariance @ weighted.T)  # the fit's effective number of parameters
        return theta, covariance, hat

    theta, covariance, hat = solve(sigma_joint)
    residual = target - design @ theta
    rows = len(target)
    dof = max(rows - hat, 1.0) / rows
    scatter = np.array([math.sqrt(np.mean(residual[joint_of_row == j] ** 2) / dof) if np.any(joint_of_row == j) else math.nan
                        for j in range(len(joints))])
    sigma_joint = np.where(np.isfinite(scatter), np.maximum(scatter, floor_joint), sigma_joint)
    theta, covariance, hat = solve(sigma_joint)
    residual = target - design @ theta
    ratio = np.sqrt(np.diag(covariance)) / prior_sd

    def source(value):
        return "data" if value <= _DATA_RATIO else "prior"

    masses, moments, mass_source, moment_source, ratios = {}, {}, {}, {}, {}
    for index, body in enumerate(bodies):
        mass, moment = theta[4 * index], theta[4 * index + 1: 4 * index + 4]
        ratios[body] = {name: round(float(value), 4) for name, value in zip(("m", "hx", "hy", "hz"), ratio[4 * index: 4 * index + 4])}
        mass_source[body] = source(ratio[4 * index])
        moment_source[body] = [source(value) for value in ratio[4 * index + 1: 4 * index + 4]]
        moments[body] = [float(value) for value in moment]
        if math.isfinite(mass) and mass > 0:
            masses[body] = float(mass)
    missing = tuple(body for body in bodies if body not in masses)
    evidence = {
        "model": "first moments",
        "first_moments_kg_m": moments,
        "com_m": {body: [value / masses[body] for value in moments[body]] for body in masses},
        "mass_source": mass_source,
        "first_moment_source": moment_source,
        "posterior_over_prior": ratios,
        "data_rule": f"data when posterior sd <= {_DATA_RATIO:g} x prior sd (ridge around the CAD: mass sd {_MASS_PRIOR_FRACTION:g} x m, "
                     f"COM sd {_COM_PRIOR_M:g} m per axis, through h = m c)",
        "row_sigma_nm": {joint: float(value) for joint, value in zip(joints, sigma_joint)},
        "paired_sweeps": len(matrix), "rows": rows, "effective_parameters": float(hat),
        "rms_effort_error": float(np.sqrt(np.mean(residual ** 2))),
        "rms_effort_error_by_joint": {joint: float(np.sqrt(np.mean(residual[joint_of_row == j] ** 2)))
                                      for j, joint in enumerate(joints) if np.any(joint_of_row == j)},
        "torque_scale": {joint: float(value) for joint, value in zip(joints, scale)},
    }
    detail = (f"masses and first moments fitted: {sum(value == 'data' for value in mass_source.values())} of {len(bodies)} masses "
              "identified by the runs, the others anchored by the CAD prior (evidence mass_source)")
    return MassParameters(ok=bool(masses) and not missing, masses_kg=masses, missing=missing,
                          detail="some masses came out non-positive: " + ", ".join(missing) if missing else detail, evidence=evidence)


def _caps(rd, joints):
    import numpy as np

    caps = rd.joint_limits().select(joints).max_effort
    caps = np.full(len(joints), np.nan) if caps is None else np.asarray(caps, dtype=float)
    # WHY 1 N.m where a description gives no cap: only the first pass's weights read it, the second is each joint's own scatter
    return np.where(np.isfinite(caps) & (caps > 0), caps, 1.0)


def predict_gravity(rd, estimate, positions):
    """Holding torque (N.m, physical: the units the fit's torque scale put the masses in) at each of `positions` (n x joints, in
    `mass_joint_names` order) from a MassParameters `estimate`: (n, joints).

    A first-moment fit (its evidence carries "first_moments_kg_m") through the description's gravity regressor, any body it does not
    give at its CAD prior; a mass-only fit through `gravity_terms`, any mass it does not give at its nominal value.
    """
    import numpy as np

    positions = np.atleast_2d(np.asarray(positions, dtype=float))
    masses = dict(estimate.masses_kg)
    moments = (estimate.evidence or {}).get("first_moments_kg_m")
    seam = _first_moment_seam(rd)
    if seam and moments is not None:
        parameters, regressor = seam
        theta = []
        for body, value in parameters.items():
            cad = np.asarray(value, dtype=float).reshape(4)
            found = body in masses and body in moments
            theta.extend((float(masses[body]), *map(float, moments[body])) if found else cad)
        theta = np.asarray(theta)
        rows = [regressor(position) for position in positions]
        return np.array([np.asarray(fixed) + np.asarray(columns) @ theta for fixed, columns in rows])
    values = np.array([float(masses.get(key, nominal)) for key, nominal in rd.nominal_masses_kg.items()])
    rows = [rd.gravity_terms(position) for position in positions]
    return np.array([np.asarray(fixed) + np.asarray(columns) @ values for fixed, columns in rows])


__all__ = ["identify_masses", "mass_id_sequence", "predict_gravity"]
