"""Friction per drive, with no hands: constant-speed out-and-back sweeps at a speed ladder and two-sided breakaway ramps; the fits are
sim2real's (fit/load_friction.py with fit/feedforward.py beside it, fit/breakaway.py).

    plan = friction_plan(rd, config, poses, drives=("revolute_6",), prior=today)     # per drive: two poses that load it differently
    runs = [run(sequence) for sequence in friction_sequences(rd, config, plan)]       # one sequence per drive
    fit = identify_friction(rd, runs, plan=plan)                                      # {"drives": {joint: {"coulomb_nm", "load_coeff", ...}}}
    check = check_friction(rd, fit, runs, plan=plan, prior=today)                     # held-out speed, feedback share vs today's constants

Zach, Daily Note 2026-12-02: "also one for like Calibrate Friction"; "Plan, Execute data collection, fit". Prior art: the bench
feedforward routine (sim2real arm.feedforward_bench: paired out-and-back runs, moving rows only, gravity fitted with the friction), the
UR wrist rig's two-sided breakaway (servo.breakaway_two_sided), and BAM's M3 (Duclusaud et al. 2024; Hamon, Gautier & Garrec 2011):
in a geared joint Coulomb friction grows with the torque carried, Fc = Fc0 + Kl |tau|.

The plan, per drive (the other joints held at the pose, each held joint's gravity feed-forward following the chain as it moves):
- sweeps: at each of two poses (the pair whose nominal gravity loads this drive most differently, so Kl separates from Fc0), out and back
  over +-span at each speed of the ladder, one command tape per leg (`ServoCommandTrajectory`, played row per control period); one more
  speed is swept and held out of the fit, for the check;
- breakaway: at the first pose, `cycles` x (a stiff hold, then a feed-forward ramp each way on top of the nominal gravity under the same
  stiffness, then a stiff hold). The board's torque as the output broke away (`_breakaways`) is the breakaway: up = G + S, down = G - S.
  WHY a feed-forward ramp and not the wrist rig's cap ramp: the five-bar's J2 / C1 carry 2-5 N.m of gravity, far past their breakaway, so a
  low cap never holds them; the ramp rides on the nominal gravity, and the stiffness bounds the travel after the output leaves.

The fit, per drive (on the board's torque: the units its feed-forward is commanded in; a Kt scale converts to the joint's): the nominal
gravity is subtracted as known, a local offset and slope per pose absorb what the CAD gravity misses there, and the friction is fitted
twice, Kl = 0 (feedforward.fit, the plain odd-in-v fit) and with the load term (load_friction.fit). The static level at zero load is the
breakaway's less Kl x the torque it was read at. Each run's board temperature is logged (a covariate for later; not fitted on).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from .kt_scale import nominal_gravity

SPEEDS = (0.05, 0.12, 0.3)
HELD_OUT_SPEED = 0.2
SPAN_RAD = 0.12
MOVING_RAD_S = 0.02
# WHY 0.1 mrad (2.6 encoder counts at 163840 / rev), not 2 mrad: under the stiff hold a drive that breaks away slips a fraction of a
# mrad, sticks, and slips again as the ramp climbs (the sealed twin's J2, 2026-12-02); 2 mrad is crossed three slips later, 0.1 N.m up
# the ramp, and even 0.3 mrad reads J2's static 9 % high (the hold's spring, 150 N.m/rad x 0.3 mrad, and the ramp while it creeps
# there); 0.1 mrad reads it 3 % high. A board whose encoder jitters more at rest needs a larger one: the plan's `leave_rad`
LEAVE_RAD = 0.0001
RAMP_S = 3.0
HOLD_S = 0.8
DWELL_S = 0.3
ACCEL_S = 0.1
FOLLOW_TOL_RAD = 0.08
CRUISE_SKIP = 0.25  # the share of a sweep leg's cruise the fit skips (cruise_window's WHY)
# WHY three times mass_id's stiffness (4 x cap) on the heavy drives: at 4 x cap a J2 swept at 0.05 rad/s stick-slips on the sealed twin
# (2026-12-02: 53 of 260 rows at the commanded speed), and a slipping row's speed and torque anti-correlate, which the odd-in-v fit reads
# as zero viscous friction; the wrist keeps the 25 N.m/rad floor
STIFFNESS_PER_CAP = 12.0
DAMPING_PER_CAP = 0.25


def _joints(rd: Any, config: Any) -> tuple[str, ...]:
    names = getattr(rd, "mass_joint_names", None)
    return tuple(config.joints.names if names is None else names)


def _limits(rd, joints):
    import numpy as np

    limits = rd.joint_limits().select(joints)
    inf = [np.inf] * len(joints)
    return (np.asarray(limits.min_position if limits.min_position is not None else [-np.inf] * len(joints), float),
            np.asarray(limits.max_position if limits.max_position is not None else inf, float),
            np.asarray(limits.max_velocity if limits.max_velocity is not None else inf, float),
            np.asarray(limits.max_effort, float))


def friction_plan(rd: Any, config: Any, poses: Sequence[Sequence[float]], *, drives: Sequence[str], prior: Mapping[str, Mapping[str, float]],
                  speeds: Sequence[float] = SPEEDS, held_out_speed: float = HELD_OUT_SPEED, span_rad: float = SPAN_RAD,
                  period_s: float = 0.02, cycles: int = 2, effort_fraction: float = 0.75, leave_rad: float = LEAVE_RAD) -> dict:
    """Per drive: the sweep poses, the speeds, the breakaway's ramp. Plain data (it is written to the run folder)."""
    import numpy as np

    joints = _joints(rd, config)
    low, high, speed_caps, caps = _limits(rd, joints)
    entries, skipped = [], {}
    candidates = [np.asarray(pose, float) for pose in poses]
    for drive in drives:
        if drive not in joints:
            raise ValueError(f"friction drive {drive!r} is not one of {joints}")
        j = joints.index(drive)
        coulomb = float(prior.get(drive, {}).get("coulomb_nm", math.nan))
        if not math.isfinite(coulomb) or coulomb <= 0:
            skipped[drive] = "no Coulomb prior to size the breakaway ramp"
            continue
        usable = []
        for pose in candidates:
            if pose.shape != (len(joints),) or pose[j] - span_rad < low[j] or pose[j] + span_rad > high[j]:
                continue
            gravity = nominal_gravity(rd, pose)
            if abs(gravity[j]) + 3.0 * coulomb > effort_fraction * caps[j]:
                continue
            usable.append((pose, float(gravity[j])))
        if not usable:
            skipped[drive] = "no candidate pose leaves the span and the effort margin"
            continue
        # WHY the most differently loaded pair, apart by more than two spans: Kl separates from Fc0 only across loads, and the fit tells
        # the poses apart by this drive's own angle
        pair = [usable[0]]
        best = -1.0
        for a in range(len(usable)):
            for b in range(a + 1, len(usable)):
                if abs(usable[a][0][j] - usable[b][0][j]) > 2.5 * span_rad and abs(abs(usable[a][1]) - abs(usable[b][1])) > best:
                    best, pair = abs(abs(usable[a][1]) - abs(usable[b][1])), [usable[a], usable[b]]
        first = pair[0][0]
        ramp = min(4.0 * coulomb + 0.25, 0.9 * (effort_fraction * caps[j] - abs(pair[0][1])))
        top = float(speed_caps[j])
        entries.append({"drive": drive, "poses": [pose.tolist() for pose, _ in pair], "gravity_nm": [g for _, g in pair],
                        "speeds": [min(float(s), top) for s in speeds], "held_out_speed": min(float(held_out_speed), top),
                        "breakaway_pose": first.tolist(), "breakaway_max_nm": float(ramp), "ramp_s": RAMP_S, "cycles": int(cycles),
                        "prior_coulomb_nm": coulomb})
    if not entries:
        raise ValueError("no drive can be swept: " + "; ".join(f"{d}: {w}" for d, w in skipped.items()))
    return {"joints": list(joints), "drives": entries, "skipped": skipped, "span_rad": float(span_rad), "period_s": float(period_s),
            "leave_rad": float(leave_rad), "moving_rad_s": MOVING_RAD_S}


def _gains(caps):
    import numpy as np

    return np.maximum(STIFFNESS_PER_CAP * caps, 25.0), np.maximum(DAMPING_PER_CAP * caps, 1.0)


def _leg(rd, joints, pose, j, start, end, speed, period_s, caps):
    """A command tape moving drive j from `start` to `end` at `speed` (a short trapezoid), then DWELL_S still, the other joints at `pose`;
    every row's feed-forward is the nominal gravity there."""
    import numpy as np
    from robot_msgs.trajectory import ServoCommandTrajectory

    distance = abs(end - start)
    direction = math.copysign(1.0, end - start) if distance else 0.0
    ramp = min(ACCEL_S, distance / max(speed, 1e-9) / 2)
    cruise = distance / speed - ramp if distance else 0.0
    total = 2 * ramp + cruise
    t = np.arange(0.0, total + DWELL_S + period_s / 2, period_s)
    accel = speed / ramp if ramp > 0 else 0.0
    moving = np.minimum(t, total)
    s = np.where(moving < ramp, 0.5 * accel * moving ** 2,
                 np.where(moving < ramp + cruise, 0.5 * accel * ramp ** 2 + speed * (moving - ramp),
                          distance - 0.5 * accel * np.maximum(total - moving, 0.0) ** 2))
    v = np.where(t < ramp, accel * t, np.where(t < ramp + cruise, speed, np.where(t < total, accel * np.maximum(total - t, 0.0), 0.0)))
    positions = np.tile(pose, (len(t), 1))
    positions[:, j] = start + direction * np.clip(s, 0.0, distance)
    velocities = np.zeros_like(positions)
    velocities[:, j] = direction * v
    stiffness, damping = _gains(caps)
    feedforward = np.array([nominal_gravity(rd, row) for row in positions])
    return ServoCommandTrajectory(t=t, joint_names=joints, positions=positions, velocities=velocities, feedforward_effort=feedforward,
                                  stiffness=np.tile(stiffness, (len(t), 1)), damping=np.tile(damping, (len(t), 1)),
                                  max_effort=np.tile(caps, (len(t), 1)))


def _ramp(rd, joints, pose, j, direction, top_nm, ramp_s, period_s, caps):
    """A command tape holding `pose` under the stiff gains while drive j's feed-forward rises from its nominal gravity by up to top_nm."""
    import numpy as np
    from robot_msgs.trajectory import ServoCommandTrajectory

    t = np.arange(0.0, ramp_s + period_s / 2, period_s)
    stiffness, damping = _gains(caps)
    feedforward = np.tile(nominal_gravity(rd, pose), (len(t), 1))
    feedforward[:, j] += direction * top_nm * t / ramp_s
    return ServoCommandTrajectory(t=t, joint_names=joints, positions=np.tile(pose, (len(t), 1)), velocities=np.zeros((len(t), len(joints))),
                                  feedforward_effort=feedforward, stiffness=np.tile(stiffness, (len(t), 1)),
                                  damping=np.tile(damping, (len(t), 1)), max_effort=np.tile(caps, (len(t), 1)))


def friction_sequences(rd: Any, config: Any, plan: Mapping[str, Any]) -> tuple[Any, ...]:
    """One JointCommandSequence per planned drive, named `friction <drive>`: approach each pose, the sweeps (steps `fr <drive> p<k>
    v<i>|held pre|out|back|ret`), then the breakaway at the first pose (steps `brk <drive> up|down <cycle>`, with `... hold` between).
    Pure: the same plan gives the same sequences."""
    import numpy as np
    from robot_msgs.control import JointCommand, JointCommandSequence
    from robot_msgs.control.helpers import follow
    from robot_msgs.control.joint_command import Reached
    from robot_msgs.control.primitives import Command, Condition, Delay

    joints = tuple(plan["joints"])
    if not set(joints).issubset(config.joints.names):
        raise ValueError(f"friction needs configured drives for {joints}")
    _, _, speed_caps, caps = _limits(rd, joints)
    stiffness, damping = _gains(caps)
    period, span = float(plan["period_s"]), float(plan["span_rad"])
    sequences = []
    for entry in plan["drives"]:
        j = joints.index(entry["drive"])
        steps = []

        def approach(pose, name):
            ff = nominal_gravity(rd, pose)
            return [Command(tuple(JointCommand.to(joint, float(a), speed=float(min(0.3, cap_v)), max_effort=float(c), stiffness=float(p),
                                                  damping=float(d), feedforward_effort=float(f))
                                  for joint, a, cap_v, c, p, d, f in zip(joints, pose, speed_caps, caps, stiffness, damping, ff, strict=True)),
                            name=name),
                    Condition((Reached(joints=joints, tolerance=0.12),), name=name), Delay(0.5, name=f"{name} settle")]

        def tape(t, name):
            return follow(t, tolerance=FOLLOW_TOL_RAD, timeout=float(t.t[-1]) + 2.0, name=name)

        for k, pose in enumerate(np.asarray(entry["poses"], float)):
            steps += approach(pose, f"fr {entry['drive']} p{k} approach")
            tags = [(f"v{i}", speed) for i, speed in enumerate(entry["speeds"])]
            if k == 0:
                tags.append(("held", entry["held_out_speed"]))
            center = float(pose[j])
            transfer = max(0.1, max(entry["speeds"]))
            for tag, speed in tags:
                prefix = f"fr {entry['drive']} p{k} {tag}"
                steps += tape(_leg(rd, joints, pose, j, center, center - span, transfer, period, caps), f"{prefix} pre")
                steps += tape(_leg(rd, joints, pose, j, center - span, center + span, speed, period, caps), f"{prefix} out")
                steps += tape(_leg(rd, joints, pose, j, center + span, center - span, speed, period, caps), f"{prefix} back")
                steps += tape(_leg(rd, joints, pose, j, center - span, center, transfer, period, caps), f"{prefix} ret")
        pose = np.asarray(entry["breakaway_pose"], float)
        steps += approach(pose, f"brk {entry['drive']} approach")
        for cycle in range(int(entry["cycles"])):
            for word, direction in (("up", 1.0), ("down", -1.0)):
                steps += tape(_ramp(rd, joints, pose, j, direction, 0.0, HOLD_S, period, caps), f"brk {entry['drive']} {word} {cycle} hold")
                steps += tape(_ramp(rd, joints, pose, j, direction, entry["breakaway_max_nm"], entry["ramp_s"], period, caps),
                              f"brk {entry['drive']} {word} {cycle}")
        steps += tape(_ramp(rd, joints, pose, j, 1.0, 0.0, HOLD_S, period, caps), f"brk {entry['drive']} release")
        sequences.append(JointCommandSequence(name=f"friction {entry['drive']}", joint_names=joints, steps=tuple(steps)))
    return tuple(sequences)


# ------------------------------------------------------------------------------------------------ reading the runs


def _arrays(run, joints):
    import numpy as np

    order = tuple(run.states[0].name)
    index = [order.index(joint) for joint in joints]
    stamps = np.array([state.header.stamp for state in run.states])

    def column(field):
        return np.array([np.full(len(joints), np.nan) if getattr(state, field) is None else np.asarray(getattr(state, field), float)[index]
                         for state in run.states])

    return stamps, column("position"), column("velocity"), column("effort"), column("temperature")


def _bounds(run) -> dict[str, tuple[float, float]]:
    out = {}
    steps = list(run.steps)
    end = float(run.states[-1].header.stamp)
    for k, (start, name) in enumerate(steps):
        out.setdefault(str(name), (float(start), float(steps[k + 1][0]) if k + 1 < len(steps) else end))
    return out


def _run_of(runs, drive):
    for run in runs:
        if str(run.name) == f"friction {drive}" and run.states:
            return run
    return None


def cruise_window(speed: float, span_rad: float) -> tuple[float, float]:
    """(start, end) seconds into a sweep leg (2 x span at `speed`, `_leg`'s trapezoid) of the part the fit may read: the commanded cruise,
    less its first CRUISE_SKIP share. WHY the command's clock and not the measured speed: picking rows by how fast the joint went would
    select on the very friction being measured; WHY skip the start: the drive breaks away and catches up with the ramp there (its inertia
    and its static friction both in the torque), which an odd-in-v friction fit has no column for."""
    distance = 2.0 * span_rad
    ramp = min(ACCEL_S, distance / speed / 2)
    cruise = distance / speed - ramp
    return ramp + CRUISE_SKIP * cruise, ramp + cruise


def _sweep(run, joints, j, prefix, speed, span_rad, center):
    """(t, q, leg speed, effort) of drive j over the cruise of `<prefix> out` and then of `<prefix> back` (cruise_window), only where the
    drive is within (1 - 2 CRUISE_SKIP) x span of `center`, one out-and-back trajectory; or None. The speed of every row is its leg's mean
    measured speed.

    WHY the same band both ways (found on the sealed twin, 2026-12-02): skipping the start of each leg's cruise alone leaves the way out
    over the upper part of the span and the way back over the lower part, so the fit's local gravity slope (q - center) correlates with
    sign(v). WHY the leg's speed and not each row's: inside a leg the measured speed ripples (+-0.025 rad/s on the twin) and the board's
    own damping answers every ripple (effort -= kd x the ripple, kd 3 N.m.s/rad), so a row-by-row speed column reads the controller, not
    the friction (net viscous -0.05 N.m.s/rad where the truth is +0.23); across the ladder's legs the speed is what the friction sees, and
    it is also the speed a feed-forward is commanded with."""
    import numpy as np

    bounds = _bounds(run)
    if f"{prefix} out" not in bounds or f"{prefix} back" not in bounds:
        return None
    stamps, q, qd, effort, _ = _arrays(run, joints)
    start, end = cruise_window(float(speed), float(span_rad))
    band = (1.0 - 2.0 * CRUISE_SKIP) * float(span_rad)
    inside = np.abs(q[:, j] - float(center)) <= band
    keep = np.zeros(len(stamps), bool)
    speed_of_row = np.zeros(len(stamps))
    for leg in ("out", "back"):
        begin = bounds[f"{prefix} {leg}"][0]
        rows = (stamps >= begin + start) & (stamps <= begin + end) & inside
        if rows.sum() < 5:
            return None
        keep |= rows
        speed_of_row[rows] = float(np.mean(qd[rows, j]))
    return stamps[keep], q[keep][:, j], speed_of_row[keep], effort[keep][:, j]


def _known_gravity(rd, pose, j):
    """Drive j's nominal gravity along its own sweep, the other joints at `pose`: (N,) q_j -> (N,) N.m."""
    import numpy as np

    def known(q):
        q = np.asarray(q, float).reshape(-1)
        rows = np.tile(np.asarray(pose, float), (len(q), 1))
        rows[:, j] = q
        return np.array([nominal_gravity(rd, row)[j] for row in rows])

    return known


def _drive_model(rd, entry, j):
    """For one drive's fit: the known torque (its nominal gravity at whichever of its poses a row is nearest, by its own angle) and the
    regressor (a local offset and slope per pose: what the CAD gravity misses there)."""
    import numpy as np

    poses = np.asarray(entry["poses"], float)
    centers = poses[:, j]
    knowns = [_known_gravity(rd, pose, j) for pose in poses]

    def which(q):
        return np.argmin(np.abs(np.asarray(q, float).reshape(-1, 1) - centers[None, :]), axis=1)

    def known(q, qd=None, qdd=None):
        q = np.asarray(q, float).reshape(-1)
        nearest = which(q)
        out = np.zeros(len(q))
        for k, fn in enumerate(knowns):
            pick = nearest == k
            if pick.any():
                out[pick] = fn(q[pick])
        return out.reshape(-1, 1)

    def regressor(q):
        q = np.asarray(q, float).reshape(-1)
        nearest = which(q)
        y = np.zeros((len(q), 1, 2 * len(centers)))
        for k, center in enumerate(centers):
            pick = nearest == k
            y[pick, 0, 2 * k] = 1.0
            y[pick, 0, 2 * k + 1] = q[pick] - center
        return y

    return known, regressor


def _trajectory(drive, t, q, qd):
    import numpy as np
    from robot_msgs.trajectory import JointTrajectory

    acceleration = np.gradient(qd, t) if len(t) > 2 else np.zeros_like(qd)
    return lambda effort: JointTrajectory(t=t - t[0], joint_names=(drive,), positions=q[:, None], velocities=qd[:, None],
                                          accelerations=acceleration[:, None], effort=effort[:, None])


def _breakaways(run, joints, j, drive, cycles, leave_rad):
    """Per cycle (tau_up, tau_down): the board's torque as the drive broke away each way (the stuck ramp's line, at the last sample
    before it left its start by leave_rad); NaN when it never left."""
    import numpy as np

    bounds = _bounds(run)
    stamps, q, _, effort, _ = _arrays(run, joints)
    pairs = []
    for cycle in range(cycles):
        read = []
        for word, direction in (("up", 1.0), ("down", -1.0)):
            name = f"brk {drive} {word} {cycle}"
            if name not in bounds:
                read.append(math.nan)
                continue
            start, end = bounds[name]
            keep = np.flatnonzero((stamps >= start) & (stamps < end))
            if len(keep) < 10:
                read.append(math.nan)
                continue
            base = float(np.mean(q[keep[:5], j]))
            left = np.flatnonzero(direction * (q[keep, j] - base) > leave_rad)
            # WHY the stuck ramp's line at the last sample before it left, not that sample: once it breaks away the friction drops to its
            # sliding level and the drive slides until the stiff hold's spring takes the excess, so the last sample already reads less
            # than the breakaway; and not the largest sample either: the board's damping answers the encoder's speed ripple, so a
            # sample scatters by ~0.08 N.m and the largest of a hundred reads ~2 sigma high. While it is stuck the torque is the
            # feed-forward ramp plus a constant spring, a line in time, so the line through those samples reads it without the scatter
            if len(left) and left[0] > 2:
                stuck = keep[: left[0]]
                slope, offset = np.polyfit(stamps[stuck], effort[stuck, j], 1)
                read.append(float(slope * stamps[stuck[-1]] + offset))
            else:
                read.append(math.nan)
        pairs.append(tuple(read))
    return pairs


def identify_friction(rd: Any, runs: Sequence[Any], *, plan: Mapping[str, Any]) -> dict:
    """Per drive, plain data: Fc0, Kl, net viscous (the load-term fit), the plain fit's Coulomb and viscous, the static level (at the
    breakaway pose's load and at zero load), the gravity the breakaway read there, how far the plain fit's gravity sits from the load
    fit's, the held-out residual, and each run's mean board temperature. Units: the board's N.m."""
    import numpy as np
    from sim2real.fit import breakaway, load_friction  # noqa: PLC0415  WHY lazy: the fits are sim2real's, imported only when called

    joints = tuple(plan["joints"])
    drives, failures = {}, []
    for entry in plan["drives"]:
        drive = entry["drive"]
        j = joints.index(drive)
        run = _run_of(runs, drive)
        if run is None or run.status != "done":
            failures.append(f"{drive}: its sweep run {'is missing' if run is None else 'ended ' + str(run.status)}")
            continue
        known, regressor = _drive_model(rd, entry, j)
        measured = {}
        for k in range(len(entry["poses"])):
            for i in range(len(entry["speeds"])):
                sweep = _sweep(run, joints, j, f"fr {drive} p{k} v{i}", entry["speeds"][i], plan["span_rad"], entry["poses"][k][j])
                if sweep is not None:
                    t, q, qd, effort = sweep
                    measured[f"{drive} p{k} v{i}"] = _trajectory(drive, t, q, qd)(effort)
        if len(measured) < 3:
            failures.append(f"{drive}: only {len(measured)} usable sweeps")
            continue
        coulomb_prior = float(entry["prior_coulomb_nm"])
        try:
            # WHY the nominal gravity as `inertial`: the fit subtracts it from the board's torque as a known term, and the regressor fits
            # only the local correction (an offset and a slope per pose)
            found = load_friction.fit(measured, regressor, inertial=lambda q, qd, qdd: known(q), moving_rad_s=plan["moving_rad_s"],
                                      pair_tol_rad=0.02, min_load_spread_nm=max(1.0, 2.5 * coulomb_prior))
        except ValueError as error:
            failures.append(f"{drive}: {error}")
            continue
        kl = float(found.load[0])
        pairs = _breakaways(run, joints, j, drive, int(entry["cycles"]), float(plan["leave_rad"]))
        ups = [up for up, down in pairs if math.isfinite(up) and math.isfinite(down)]
        downs = [-down for up, down in pairs if math.isfinite(up) and math.isfinite(down)]
        static = static0 = gravity_at_pose = math.nan
        static_why = ""
        if ups:
            read = breakaway.two_sided(ups, downs, tick_nm=entry["breakaway_max_nm"] / entry["ramp_s"] * plan["period_s"])
            carried = float(np.median([(abs(u) + abs(d)) / 2 for u, d in zip(ups, downs, strict=True)]))
            static, static0, gravity_at_pose = read.static_nm, read.static_nm - kl * carried, -read.load_nm
        else:
            static_why = f"never left its start under {entry['breakaway_max_nm']:.2f} N.m of ramp, either way"
        _, _, _, _, temperature = _arrays(run, joints)
        drives[drive] = {
            "coulomb_nm": float(found.coulomb[0]), "coulomb_ci95": list(found.coulomb_ci95[0]), "load_coeff": kl,
            "load_coeff_ci95": list(found.load_ci95[0]), "load_identified": bool(found.load_identified[0]),
            "load_spread_nm": float(found.load_spread_nm[0]), "viscous_nm_s_rad": float(found.damping[0]),
            "plain_coulomb_nm": float(found.plain.coulomb[0]), "plain_viscous_nm_s_rad": float(found.plain.damping[0]),
            "gravity_shift_nm": float(found.gravity_shift_nm[0]), "held_out_residual_nm": float(found.residual_nm[0]),
            "local_gravity": [float(v) for v in found.theta], "static_at_pose_nm": static, "static_nm": static0,
            "breakaway_gravity_nm": gravity_at_pose,
            "breakaway_gravity_residual_nm": gravity_at_pose - float(nominal_gravity(rd, entry["breakaway_pose"])[j]),
            "breakaway_pairs_nm": [list(pair) for pair in pairs], "static_why": static_why, "rows": int(found.rows),
            "temperature_c": float(np.nanmean(temperature[:, j])) if np.isfinite(temperature[:, j]).any() else None,
        }
    return {"units": "the board's N.m (what a feed-forward command carries)", "drives": drives, "failures": failures,
            "identified": list(drives)}


def check_friction(rd: Any, fit: Mapping[str, Any], runs: Sequence[Any], *, plan: Mapping[str, Any],
                   prior: Mapping[str, Mapping[str, float]], max_held_out_nm: float = 0.15) -> dict:
    """On each drive's held-out-speed sweep: the fitted feed-forward (nominal gravity + the fit's local correction + Fc0, Kl, viscous)
    against today's constants (nominal gravity + the prior's Coulomb and viscous), by sim2real's feedback share (RMS(effort - ff) /
    RMS(effort) on moving rows, pooled over drives). Passes when the fitted one is lower, its held-out RMS error is within
    `max_held_out_nm` on every drive, and every value is physical."""
    import numpy as np
    from sim2real.fit import load_friction  # noqa: PLC0415  WHY lazy: as identify_friction
    from sim2real.metrics.actuator import feedback_share  # noqa: PLC0415

    joints = tuple(plan["joints"])
    efforts, fitted, today, moving, per_drive, failures = [], [], [], [], {}, list(fit.get("failures", ()))
    for entry in plan["drives"]:
        drive = entry["drive"]
        found = fit["drives"].get(drive)
        run = _run_of(runs, drive)
        if found is None:
            continue
        if run is None:
            # WHY a failure, not a skip (the Codex goal audit, 2026-12-02): a fitted drive whose recording is missing is unvalidated,
            # and the other drives must not pass the check for it
            failures.append(f"{drive}: no held-out sweep (its recording is missing), so its fit is not validated")
            continue
        j = joints.index(drive)
        if not (found["coulomb_nm"] > 0.0 and 0.0 <= found["load_coeff"] < 0.5
                and (not math.isfinite(found["static_nm"]) or found["static_nm"] > 0.0)):
            failures.append(f"{drive}: not physical (Fc0 {found['coulomb_nm']:.3f} N.m, Kl {found['load_coeff']:.3f}, static "
                            f"{found['static_nm']:.3f} N.m)")
        sweep = _sweep(run, joints, j, f"fr {drive} p0 held", entry["held_out_speed"], plan["span_rad"], entry["poses"][0][j])
        if sweep is None:
            failures.append(f"{drive}: no held-out sweep")
            continue
        _, q, qd, effort = sweep
        known, regressor = _drive_model(rd, entry, j)
        gravity = known(q)[:, 0] + regressor(q)[:, 0, :] @ np.asarray(found["local_gravity"], float)
        ff_fit = load_friction.predict_torque(gravity[:, None], [found["coulomb_nm"]], [found["load_coeff"]], [found["viscous_nm_s_rad"]],
                                              qd[:, None])[:, 0]
        today_prior = prior.get(drive, {})
        ff_today = known(q)[:, 0] + np.sign(qd) * float(today_prior.get("coulomb_nm", 0.0)) + qd * float(today_prior.get("viscous_nm_s_rad", 0.0))
        rows = np.abs(qd) >= plan["moving_rad_s"]
        error = float(np.sqrt(np.mean((effort - ff_fit)[rows] ** 2))) if rows.any() else math.nan
        per_drive[drive] = {"held_out_rms_nm": error, "held_out_speed": entry["held_out_speed"],
                            "today_rms_nm": float(np.sqrt(np.mean((effort - ff_today)[rows] ** 2))) if rows.any() else math.nan}
        if not error <= max_held_out_nm:
            failures.append(f"{drive}: held-out RMS {error:.3f} N.m over {max_held_out_nm:g}")
        efforts.append(effort)
        fitted.append(ff_fit)
        today.append(ff_today)
        moving.append(rows)
    share = {"fitted": math.nan, "today": math.nan}
    if efforts:
        stack = [np.concatenate(values)[:, None] for values in (efforts, fitted, today)]
        mask = np.concatenate(moving)[:, None]
        share = {"fitted": feedback_share(stack[0], stack[1], mask), "today": feedback_share(stack[0], stack[2], mask)}
        if not share["fitted"] < share["today"]:
            failures.append(f"the fitted feed-forward's feedback share {share['fitted']:.3f} is not below today's {share['today']:.3f}")
    else:
        failures.append("no drive has a held-out sweep to check")
    return {"passed": not failures, "failures": failures, "drives": per_drive, "feedback_share": share,
            "max_held_out_nm": max_held_out_nm}


__all__ = ["check_friction", "friction_plan", "friction_sequences", "identify_friction"]
