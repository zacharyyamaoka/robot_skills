"""Torque-constant scale per drive from a weighed mass in the claw: plan, the paired dithers, the differences; the fit is sim2real's.

    plan = kt_plan(rd, config, poses, check_poses, planned_mass_kg=0.5, friction_nm=prior)        # which poses load which drive enough
    bare = kt_sequence(rd, config, plan, payload_kg=0.0)                                           # the same dithers bare ...
    held = kt_sequence(rd, config, plan, payload_kg=grams / 1000)                                  # ... and with the weight clamped
    fit = identify_kt(rd, (run_bare,), (run_held,), plan=plan, mass_kg=grams / 1000)               # {"drives": {joint: {"kt_scale", ...}}}
    check = check_kt(rd, fit, (run_bare,), (run_held,), plan=plan, mass_kg=grams / 1000)          # held-out poses, plausible scales

Zach, Daily Note 2026-12-02 ("# Gravity calibration"): "I want a subtree for like Calibrate KT", "our cheapo version" of a dynamometer;
the prior art is the rack's T6 (bam_rack_twin drive_gain.py, catalog routine servo.known_mass) and Rhoban's BAM (Duclusaud et al.: known
masses on a pendulum, actuator-level models).

The measurement (what makes it a torque reference and not a mass fit): at each pose the joints dither out and back about the same point at
the same slow speed (mass_id's paired dither, `cycles` times: each out-and-back pair is one row), bare and then with the weighed mass m
clamped in the claw. Per drive and pose, the half-sum
of the two legs' board torque cancels Coulomb friction; loaded minus bare at the SAME pose and speed cancels every link's own gravity (its
CAD error included) and the load-independent friction. What is left is the board's reading of m's gravity torque, compared with
m x the per-kg column at the tool (self_weigh's virtual work, g dz/dq from the description's `tool_position`): `kt_scale` = true / reported.
What remains (sim2real fit/known_mass.py): with Fc = Fc0 + Kl |tau| (BAM's M3) the difference reads dG / (1 - Kl^2), high by Kl^2, so the
scale reads low by Kl^2 (0.6 % at Kl = 0.08; the sealed twin's rows sit 0.4-1.2 % low).

A pose excites a drive when m's torque there is at least `min_load_ratio` (1.5) x that drive's friction (Zach's study of bam_fb_v2,
2026-12-02: J2 1.9 N.m and C1 1.3 N.m at ready_to_pick for 0.5 kg; W1 0.34; J1 only tilted; W2 / W3 need wrist poses off their axes). A
drive no pose excites is named, never fitted. A pose whose bare gravity plus the weight would take a drive past `effort_fraction` of its
cap is dropped (W1 at ready_to_pick carries 0.42 N.m bare of its 1.02 N.m board cap).

The description supplies `joint_limits()`, `tool_position(joint positions) -> base xyz` (z up, m) and, optionally, the mass seam
(`gravity_terms`, `nominal_masses_kg`) for the gravity feed-forward and the pose-mismatch correction; joints are its `mass_joint_names`
(else the config's).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

GRAVITY = 9.80665
_FK_STEP = 1e-4
# WHY +-4 deg over 2.54 s (twice mass_id's +-2 deg over 1.27 s, the same 0.055 rad/s): one leg is a single row of the fit, and on the
# sealed twin (2026-12-02) mass_id's 0.58 s window scattered a row's scale by +-3 %, the longer 1.85 s window by +-1 %, at the same speed
# (so the same friction, well past the Stribeck dip) and a pose still small enough for one gravity column
_DITHER_RAD = math.radians(4.0)
_TRAVERSE_S = 2.54
_SWEEP_S = _TRAVERSE_S + 0.38
_APPROACH_SPEED = 0.3
_APPROACH_TOL_RAD = 0.12  # the approach waits for the ramp to finish, not for a gravity-loaded joint to settle exactly on it
_SETTLE_S = 0.6
_WINDOW_S = (0.45, _TRAVERSE_S - 0.24)  # the mid-leg window: past the reversal, before the stopped tail
_MIN_LEG_SPEED = 0.005
_LABEL = "kt dither"
KT_STIFFNESS_PER_CAP = 12.0  # N.m/rad per N.m of the drive's torque cap (kt_sequence's WHY)
KT_DAMPING_PER_CAP = 0.25  # N.m.s/rad per N.m of cap
KT_CYCLES = 3  # out-and-back pairs per pose: each is one row of the fit


def _joints(rd: Any, config: Any) -> tuple[str, ...]:
    names = getattr(rd, "mass_joint_names", None)
    return tuple(config.joints.names if names is None else names)


def payload_column(rd: Any, joints: Sequence[str], pose: Sequence[float]):
    """N.m per kg of mass at the tool point, per drive: g dz/dq (virtual work, the other drives held)."""
    import numpy as np

    base = dict(zip(joints, map(float, pose), strict=True))
    column = []
    for joint in joints:
        above = float(rd.tool_position({**base, joint: base[joint] + _FK_STEP})[2])
        below = float(rd.tool_position({**base, joint: base[joint] - _FK_STEP})[2])
        column.append(GRAVITY * (above - below) / (2 * _FK_STEP))
    return np.asarray(column)


def nominal_gravity(rd: Any, pose: Sequence[float]):
    """The description's own gravity torque at `pose` (its CAD masses), zeros without the mass seam."""
    import numpy as np

    terms = getattr(rd, "gravity_terms", None)
    if not callable(terms):
        return np.zeros(len(pose))
    fixed, columns = terms(np.asarray(pose, float))
    masses = np.asarray(tuple(getattr(rd, "nominal_masses_kg", {}).values()), float)
    return np.asarray(fixed, float) + (np.asarray(columns, float) @ masses if masses.size else 0.0)


def kt_plan(rd: Any, config: Any, poses: Sequence[Sequence[float]], check_poses: Sequence[Sequence[float]] = (), *,
            planned_mass_kg: float = 0.5, friction_nm: Mapping[str, float] | None = None, min_load_ratio: float = 1.5,
            effort_fraction: float = 0.75, cycles: int = KT_CYCLES) -> dict:
    """Which poses load which drive past `min_load_ratio` x its friction with `planned_mass_kg` in the claw, as plain data: joints, the
    poses kept (training first, then the check poses), `check` per pose, `excited` {joint: [pose indices]}, `max_load_nm`, `missing`
    {joint: why}, `dropped` [why]."""
    import numpy as np

    joints = _joints(rd, config)
    limits = rd.joint_limits().select(joints)
    caps = np.asarray(limits.max_effort, float)
    low = np.asarray(limits.min_position if limits.min_position is not None else [-np.inf] * len(joints), float)
    high = np.asarray(limits.max_position if limits.max_position is not None else [np.inf] * len(joints), float)
    friction = {joint: float((friction_nm or {}).get(joint, math.nan)) for joint in joints}
    kept, check, dropped, loads = [], [], [], []
    for held_out, group in ((False, poses), (True, check_poses)):
        for pose in group:
            pose = np.asarray(pose, float)
            if pose.shape != (len(joints),) or not np.all(np.isfinite(pose)):
                raise ValueError(f"a Kt pose needs one finite angle per joint {joints}, got {pose.tolist()}")
            if np.any((pose < low) | (pose > high)):
                dropped.append(f"{pose.round(4).tolist()}: outside the joint limits")
                continue
            load = planned_mass_kg * payload_column(rd, joints, pose)
            bare = nominal_gravity(rd, pose)
            over = np.abs(bare) + np.abs(load) > effort_fraction * caps
            if np.any(over):
                worst = joints[int(np.argmax((np.abs(bare) + np.abs(load)) / caps))]
                dropped.append(f"{pose.round(4).tolist()}: {worst} would carry {abs(bare[joints.index(worst)]) + abs(load[joints.index(worst)]):.2f}"
                               f" of its {caps[joints.index(worst)]:.2f} N.m cap with the weight")
                continue
            kept.append(pose.tolist())
            check.append(held_out)
            loads.append(np.abs(load))
    excited, missing, biggest = {}, {}, {}
    for j, joint in enumerate(joints):
        carried = [float(load[j]) for load in loads]
        biggest[joint] = max(carried, default=0.0)
        if not math.isfinite(friction[joint]):
            missing[joint] = "no friction prior to size the weight's torque against"
            continue
        need = min_load_ratio * friction[joint]
        excited_here = [i for i, value in enumerate(carried) if value >= need]
        if any(not check[i] for i in excited_here):
            excited[joint] = excited_here
        else:
            missing[joint] = (f"no training pose loads it past {min_load_ratio:g} x its {friction[joint]:.3g} N.m friction "
                              f"(largest {biggest[joint]:.3g} N.m with {planned_mass_kg:g} kg)")
    if not excited:
        raise ValueError("no pose loads any drive past the friction ratio: " + "; ".join(f"{j}: {w}" for j, w in missing.items()))
    return {"joints": list(joints), "poses": kept, "check": check, "excited": excited, "max_load_nm": biggest, "missing": missing,
            "dropped": dropped, "planned_mass_kg": float(planned_mass_kg), "min_load_ratio": float(min_load_ratio), "cycles": int(cycles)}


def kt_sequence(rd: Any, config: Any, plan: Mapping[str, Any], *, payload_kg: float = 0.0, name: str = "") -> Any:
    """The paired dithers at every planned pose, feed-forward = the description's gravity + `payload_kg` x the per-kg column (so the
    loaded run holds the same pose as the bare one). Pure: the same plan gives the same sequence."""
    import numpy as np
    from robot_msgs.control import JointCommand, JointCommandSequence
    from robot_msgs.control.joint_command import Reached
    from robot_msgs.control.primitives import Command, Condition, Delay

    joints = tuple(plan["joints"])
    if not set(joints).issubset(config.joints.names):
        raise ValueError(f"Kt needs configured drives for {joints}")
    limits = rd.joint_limits().select(joints)
    caps = np.asarray(limits.max_effort, float)
    speed_caps = np.asarray(limits.max_velocity if limits.max_velocity is not None else [np.inf] * len(joints), float)
    low = np.asarray(limits.min_position if limits.min_position is not None else [-np.inf] * len(joints), float)
    high = np.asarray(limits.max_position if limits.max_position is not None else [np.inf] * len(joints), float)
    # WHY three times mass_id's stiffness on the heavy drives: a drive only slides through the measuring window once the
    # position error has built up its breakaway torque; at mass_id's 4 x cap a C1 with 1.5 N.m static (the sealed twin,
    # twice today's prior) lags ~2 deg and sticks through a +-2 deg dither, so its leg never moves in the window. The
    # wrist keeps the 25 N.m/rad floor (gentle on a small drive)
    stiffness, damping = np.maximum(KT_STIFFNESS_PER_CAP * caps, 25.0), np.maximum(KT_DAMPING_PER_CAP * caps, 1.0)

    def move(target, speed):
        ff = nominal_gravity(rd, target) + payload_kg * payload_column(rd, joints, target)
        return Command(tuple(JointCommand.to(joint, float(angle), speed=float(rate), max_effort=float(cap), stiffness=float(kp),
                                             damping=float(kd), feedforward_effort=float(f))
                             for joint, angle, rate, cap, kp, kd, f in zip(joints, target, speed, caps, stiffness, damping, ff, strict=True)))

    approach = np.minimum(_APPROACH_SPEED, speed_caps)
    steps = []
    for index, pose in enumerate(np.asarray(plan["poses"], float)):
        extent = np.minimum(np.minimum(_DITHER_RAD, np.minimum(pose - low, high - pose)), speed_caps * _TRAVERSE_S / 2)
        sweep = 2 * extent / _TRAVERSE_S
        steps += [move(pose - extent, approach),
                  Condition((Reached(joints=joints, tolerance=_APPROACH_TOL_RAD),), name=f"kt approach {index}"),
                  Delay(_SETTLE_S, name=f"kt settle {index}"),
                  ]
        for cycle in range(int(plan.get("cycles", KT_CYCLES))):
            steps += [move(pose + extent, sweep), Delay(_SWEEP_S, name=f"{_LABEL} up {index} {cycle}"),
                      move(pose - extent, sweep), Delay(_SWEEP_S, name=f"{_LABEL} down {index} {cycle}")]
    label = name or f"Kt dithers, {payload_kg * 1000:g} g in the claw"
    return JointCommandSequence(name=label, joint_names=joints, steps=tuple(steps))


def _pose_means(run: Any, joints: Sequence[str]) -> dict[tuple[int, int], tuple[Any, Any, Any]]:
    """{(pose index, cycle): (mean position, half-sum of the two legs' mean torque, valid per joint)} from one recorded dither
    run."""
    import numpy as np

    if run.status != "done" or not run.states:
        return {}
    order = tuple(run.states[0].name)
    if not set(joints).issubset(order):
        return {}
    index = [order.index(joint) for joint in joints]
    windows: dict[tuple[int, int], dict[str, float]] = {}
    for start, label in run.steps:
        parts = str(label).split()
        if str(label).startswith(_LABEL + " ") and len(parts) == 5:
            windows.setdefault((int(parts[3]), int(parts[4])), {})[parts[2]] = float(start)
    stamps = np.array([state.header.stamp for state in run.states])
    out = {}
    for pose, legs in windows.items():
        if "up" not in legs or "down" not in legs:
            continue
        means = []
        for leg, direction in (("up", 1.0), ("down", -1.0)):
            keep = (stamps > legs[leg] + _WINDOW_S[0]) & (stamps < legs[leg] + _WINDOW_S[1])
            rows = [run.states[k] for k in np.flatnonzero(keep) if run.states[k].effort is not None and not run.states[k].faulted]
            if not rows:
                break
            q = np.array([np.asarray(state.position)[index] for state in rows])
            v = np.array([np.asarray(state.velocity)[index] for state in rows])
            e = np.array([np.asarray(state.effort)[index] for state in rows])
            moving = direction * v > _MIN_LEG_SPEED
            means.append((q.mean(axis=0), np.where(moving, e, 0).sum(axis=0) / np.maximum(moving.sum(axis=0), 1), moving.any(axis=0)))
        if len(means) == 2:
            (q_up, e_up, ok_up), (q_down, e_down, ok_down) = means
            out[pose] = (0.5 * (q_up + q_down), 0.5 * (e_up + e_down), ok_up & ok_down)
    return out


def _merged(runs: Sequence[Any], joints: Sequence[str]) -> dict:
    found: dict = {}
    for run in runs:
        found.update(_pose_means(run, joints))
    return found


def kt_differences(rd: Any, baseline_runs: Sequence[Any], loaded_runs: Sequence[Any], *, plan: Mapping[str, Any], mass_kg: float):
    """One row per (planned pose, cycle) recorded both bare and loaded: (reported, model, pose) with reported and model (R, J) and pose
    (R,) the row's pose index. reported = loaded minus bare friction-cancelled board torque (the same cycle of the same pose), each less
    the description's own gravity at its measured pose (so a pose the weight sagged corrects itself); model = mass_kg x the per-kg column
    at the loaded pose. NaN where a leg did not move or the plan does not count that pose for that drive."""
    import numpy as np

    joints = tuple(plan["joints"])
    bare, held = _merged(baseline_runs, joints), _merged(loaded_runs, joints)
    keys = sorted(key for key in held if key in bare and key[0] < len(plan["poses"]))
    reported = np.full((len(keys), len(joints)), np.nan)
    model = np.full((len(keys), len(joints)), np.nan)
    for row, key in enumerate(keys):
        (q_bare, e_bare, ok_bare), (q_held, e_held, ok_held) = bare[key], held[key]
        rise = (e_held - nominal_gravity(rd, q_held)) - (e_bare - nominal_gravity(rd, q_bare))
        column = mass_kg * payload_column(rd, joints, q_held)
        for j, joint in enumerate(joints):
            if ok_bare[j] and ok_held[j] and key[0] in plan["excited"].get(joint, ()):
                reported[row, j], model[row, j] = rise[j], column[j]
    return reported, model, np.array([key[0] for key in keys], dtype=int)


def identify_kt(rd: Any, baseline_runs: Sequence[Any], loaded_runs: Sequence[Any], *, plan: Mapping[str, Any], mass_kg: float) -> dict:
    """The scale per drive from the training poses (sim2real.fit.known_mass), as plain data: {"mass_kg", "drives": {joint: {"kt_scale",
    "ci95", "rows", "max_load_nm", "linear", "why"}}, "identified": [...]}."""
    import numpy as np
    from sim2real.fit import known_mass  # noqa: PLC0415  WHY lazy: the fit is sim2real's, the arrow points there only at call time

    joints = tuple(plan["joints"])
    reported, model, pose = kt_differences(rd, baseline_runs, loaded_runs, plan=plan, mass_kg=mass_kg)
    train = ~np.asarray(plan["check"], bool)[pose] if len(pose) else np.zeros(0, bool)
    found = known_mass.fit(reported[train].reshape(-1, len(joints)), model[train].reshape(-1, len(joints)), drives=joints,
                           masses_kg=np.full(int(train.sum()), float(mass_kg)))
    drives = {}
    for joint in joints:
        one = found.by_drive[joint]
        why = plan["missing"].get(joint) or one.why
        identified = math.isfinite(one.scale) and joint in plan["excited"]
        drives[joint] = {"kt_scale": float(one.scale) if identified else None,
                         "ci95": [float(v) for v in one.scale_ci95] if identified else None, "rows": int(one.rows),
                         "max_load_nm": float(plan["max_load_nm"][joint]), "linear": one.linear, "residual_nm": float(one.residual_nm),
                         "why": "" if identified else why}
    return {"mass_kg": float(mass_kg), "drives": drives, "identified": [j for j in joints if drives[j]["kt_scale"] is not None],
            "units": "true torque / the board's reported torque"}


def check_kt(rd: Any, fit: Mapping[str, Any], baseline_runs: Sequence[Any], loaded_runs: Sequence[Any], *, plan: Mapping[str, Any],
             mass_kg: float, tolerance: float = 0.05, scale_range: tuple[float, float] = (0.7, 1.3)) -> dict:
    """Held-out poses: the board's rise predicted from the fitted scale (model / scale) within `tolerance` of the measured rise (each
    pose's cycles averaged); every scale plausible (inside `scale_range`). `passed` needs at least one drive identified, every identified drive
    scored on at least one held-out pose, no held-out pose it cannot score (a non-finite or zero rise), and nothing failing."""
    import numpy as np

    joints = tuple(plan["joints"])
    reported, model, pose = kt_differences(rd, baseline_runs, loaded_runs, plan=plan, mass_kg=mass_kg)
    held_out = np.asarray(plan["check"], bool)
    drives, failures = {}, []
    for j, joint in enumerate(joints):
        scale = fit["drives"].get(joint, {}).get("kt_scale")
        if scale is None:
            continue
        plausible = scale_range[0] <= scale <= scale_range[1]
        errors, unscorable = [], []
        for index in np.flatnonzero(held_out):
            at_pose = pose == index
            # WHY NaN and inf differ: NaN is "not measured here" (a pose that doesn't load this drive is NaN by construction), inf is a
            # corrupt capture. Neither may count as a pass (the Codex goal audit, 2026-12-02).
            if (at_pose & (np.isinf(reported[:, j]) | np.isinf(model[:, j]))).any():
                unscorable.append(f"pose {index}: a non-finite rise")
                continue
            rows = at_pose & np.isfinite(reported[:, j]) & np.isfinite(model[:, j])
            if not rows.any():
                continue
            measured, predicted = float(reported[rows, j].mean()), float(model[rows, j].mean()) / scale
            error = abs(predicted - measured) / abs(measured) if measured != 0.0 else math.nan
            if not math.isfinite(error):
                unscorable.append(f"pose {index}: measured rise {measured:.3g} N.m leaves no relative error to score")
                continue
            errors.append(error)
        drives[joint] = {"plausible": plausible, "held_out_relative_error": errors, "held_out_poses": len(errors), "unscorable": unscorable}
        if not plausible:
            failures.append(f"{joint}: scale {scale:.3f} outside {scale_range[0]:g}-{scale_range[1]:g}")
        # WHY: a fit no held-out pose scored is unvalidated, whatever its training residual says
        if not errors:
            failures.append(f"{joint}: no held-out pose measured it, so its fit is not validated")
        failures.extend(f"{joint}: held-out {reason}" for reason in unscorable)
        if any(error > tolerance for error in errors):
            failures.append(f"{joint}: a held-out pose off by {100 * max(errors):.1f} % (tolerance {100 * tolerance:g} %)")
    if not drives:
        failures.append("no drive identified")
    return {"passed": not failures, "drives": drives, "failures": failures, "tolerance": tolerance, "scale_range": list(scale_range)}


__all__ = ["check_kt", "identify_kt", "kt_differences", "kt_plan", "kt_sequence", "nominal_gravity", "payload_column"]
