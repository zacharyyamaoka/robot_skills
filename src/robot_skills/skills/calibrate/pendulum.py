"""Calibrate a 1-DOF pendulum joint (the CAN 11 pendulum): its gravity load and its Coulomb and viscous friction, from the
joint encoder and the drive torque alone.

    plan = CalibratePendulum()                                  # settings; degrees and seconds where a person reads them
    sequence = plan(joint, zero_offset_rad=z, period_s=dt)      # pure: a robot_msgs JointCommandSequence
    run = run_sequence(hw, sequence)                            # robot_msgs.control's one executor, on any backend
    legs = sweep_legs(plan, run, joint, zero_offset_rad=z)      # pure: the constant-speed parts of each out-and-back pass

The fit itself is sim2real's (`sim2real.fit.feedforward.fit`, the bench feedforward estimator), called by the task leaf
`CalibratePendulum` (tasks/leaves/calibrate_pendulum.py): a skill never imports sim2real (tests/test_layers.py).

The sequence, one pass per speed of the ladder: to -span, out to +span at the speed, back to -span at the speed, return to
the bottom. Each pass is one command tape (`ServoCommandTrajectory`, a short trapezoid), held by the board's PD.

WHY this works (commissioning_agent PEP 0001 section 5, checked on the twin of record before the ruler froze): at constant
speed the drive torque is gravity plus friction, `G sin(q) + sign(v) (Fc + Fv |v|)`. The two directions over the same angles
cancel friction in their mean and gravity in their half-difference, and two or more speeds separate Coulomb from viscous.

WHY these speeds (0.8 to 1.2 rad/s) and not slower: the drive's friction changes over a Stribeck speed of 0.3 rad/s (LuGre,
twin of record), and what is left of it at the slowest speed tilts the viscous slope. With a 0.6 rad/s pass a copy with
Coulomb 38 % over nominal and viscous 58 % under read viscous 14 % high (tolerance 20 %); from 0.8 rad/s the same copy reads
it 1.3 % low (CAN 11 twin, 2026-12-10). WHY +-14 deg and not wider: the 3 N.m cap.
Gravity up to 5.6 N.m x sin 14 deg (1.35) plus friction up to 1.05 + 0.36 N.m stays under it, so no sample is saturated.

WHY the leg's mean speed for every row of it and not each row's (skills/system_id/friction_id.py `_sweep`, found on the
sealed twin 2026-12-02): inside a leg the measured speed ripples and the board's own damping answers every ripple, so a
row-by-row speed column reads the controller, not the friction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

DEG = math.pi / 180.0
APPROACH = "approach the bottom"
# step names of one pass: f"{PASS} {i} pre|out|back|ret"
PASS = "calibrate pass"


def pass_step(index: int, leg: str) -> str:
    return f"{PASS} {index} {leg}"


@dataclass(frozen=True)
class CalibratePendulum:
    """Settings for the calibration sweeps of one pendulum joint (degrees and seconds where a person reads them).

    - `span_deg`: each pass runs from -span to +span about the bottom (joint angle 0). WHY 14: the 3 N.m cap (module WHY).
    - `speeds_rad_s`: the speed ladder, one pass each. WHY from 0.8 rad/s: the Stribeck region (module WHY).
    - `transfer_rad_s`: the speed of the moves between passes (not fitted).
    - `accel_s`: each tape's speed ramp. `dwell_s`: still at the end of each tape.
    - `cruise_skip`: the share of each leg's cruise the fit drops at its start (the drive catching up with the ramp).
    - `stiffness_nm_rad`, `damping_nm_s_rad`: the board's PD on the tapes. WHY this stiff and damped (1500, 30; the ruler's
      own hold gains): the link plus rotor is 0.12 kg.m^2, and at 150 / 3 N.m.s/rad it overshot each speed ramp by 30 % and
      was still ringing when a 1.2 rad/s leg ended, so the 0.9 and 1.2 rad/s legs read friction 6 % and 18 % wrong
      (CAN 11 twin of record, 2026-12-10). At 1500 / 30 it settles inside the cruise skip and every leg reads within 1 %.
    - `max_effort_nm`: the cap on every command (the ruler's and the rig's 3 N.m).
    - `gravity_feedforward_nm`: the nominal gravity torque at horizontal fed forward on the tapes (0: none). It only eases
      the PD; the fit reads the drive's torque, whatever share of it was fed forward.
    - `follow_tolerance_deg`: a tape is done when the joint is within this of its end."""

    span_deg: float = 14.0
    speeds_rad_s: tuple[float, ...] = (0.8, 1.0, 1.2)
    transfer_rad_s: float = 0.5
    accel_s: float = 0.12
    dwell_s: float = 0.3
    cruise_skip: float = 0.25
    stiffness_nm_rad: float = 1500.0
    damping_nm_s_rad: float = 30.0
    max_effort_nm: float = 3.0
    gravity_feedforward_nm: float = 0.0
    follow_tolerance_deg: float = 3.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "speeds_rad_s", tuple(float(v) for v in self.speeds_rad_s))
        if len(self.speeds_rad_s) < 2:
            raise ValueError("CalibratePendulum needs at least two speeds: one cannot tell Coulomb from viscous friction")
        for name in ("span_deg", "transfer_rad_s", "accel_s", "stiffness_nm_rad", "max_effort_nm", "follow_tolerance_deg"):
            value = float(getattr(self, name))
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"CalibratePendulum.{name} must be finite and positive, got {value!r}")
        if any(not (math.isfinite(v) and v > 0.0) for v in self.speeds_rad_s):
            raise ValueError(f"CalibratePendulum.speeds_rad_s must be positive, got {self.speeds_rad_s}")
        if not 0.0 <= self.cruise_skip < 0.9:
            raise ValueError(f"CalibratePendulum.cruise_skip must be in [0, 0.9), got {self.cruise_skip}")

    # ------------------------------------------------------------------ the plan (pure)

    def tape(self, joint: str, start: float, end: float, speed: float, period_s: float, *, zero_offset_rad: float,
             joint_sign: float = 1.0) -> Any:
        """A command tape from joint angle `start` to `end` (rad) at `speed`: a short trapezoid, then `dwell_s` still. The
        tape is in the board's frame: board = (joint - zero_offset) / joint_sign."""
        import numpy as np  # noqa: PLC0415
        from robot_msgs.trajectory import ServoCommandTrajectory  # noqa: PLC0415

        distance = abs(end - start)
        direction = math.copysign(1.0, end - start) if distance else 0.0
        ramp = min(self.accel_s, distance / speed / 2.0) if distance else 0.0
        cruise = distance / speed - ramp if distance else 0.0
        total = 2.0 * ramp + cruise
        t = np.arange(0.0, total + self.dwell_s + period_s / 2.0, period_s)
        accel = speed / ramp if ramp > 0 else 0.0
        moving = np.minimum(t, total)
        s = np.where(moving < ramp, 0.5 * accel * moving**2,
                     np.where(moving < ramp + cruise, 0.5 * accel * ramp**2 + speed * (moving - ramp),
                              distance - 0.5 * accel * np.maximum(total - moving, 0.0) ** 2))
        v = np.where(t < ramp, accel * t, np.where(t < ramp + cruise, speed, np.where(t < total, accel * np.maximum(total - t, 0.0), 0.0)))
        angle = start + direction * np.clip(s, 0.0, distance)
        ff = np.clip(self.gravity_feedforward_nm * np.sin(angle), -self.max_effort_nm, self.max_effort_nm)
        column = lambda a: np.asarray(a, float).reshape(-1, 1)  # noqa: E731
        n = len(t)
        return ServoCommandTrajectory(
            t=t, joint_names=(joint,), positions=column((angle - zero_offset_rad) / joint_sign),
            velocities=column(direction * v / joint_sign), feedforward_effort=column(ff / joint_sign),
            stiffness=np.full((n, 1), self.stiffness_nm_rad), damping=np.full((n, 1), self.damping_nm_s_rad),
            max_effort=np.full((n, 1), self.max_effort_nm))

    def __call__(self, joint: str, *, zero_offset_rad: float, period_s: float, joint_sign: float = 1.0,
                 start_rad: float | None = None) -> Any:
        """The calibration sweeps as one JointCommandSequence. `zero_offset_rad` is the homed record's (joint = sign x board +
        zero); `start_rad` the joint angle it starts from (None: read as the bottom; the first tape then starts there)."""
        from robot_msgs.control import JointCommandSequence  # noqa: PLC0415
        from robot_msgs.control.helpers import follow  # noqa: PLC0415

        span = self.span_deg * DEG
        tolerance = self.follow_tolerance_deg * DEG
        frame = {"zero_offset_rad": float(zero_offset_rad), "joint_sign": float(joint_sign)}

        def tape(a: float, b: float, speed: float, name: str) -> list:
            trajectory = self.tape(joint, a, b, speed, period_s, **frame)
            return follow(trajectory, self.max_effort_nm, tolerance=tolerance, timeout=float(trajectory.t[-1]) + 3.0, name=name)

        steps: list = []
        here = 0.0 if start_rad is None else float(start_rad)
        steps += tape(here, 0.0, self.transfer_rad_s, APPROACH)
        for i, speed in enumerate(self.speeds_rad_s):
            steps += tape(0.0, -span, self.transfer_rad_s, pass_step(i, "pre"))
            steps += tape(-span, span, speed, pass_step(i, "out"))
            steps += tape(span, -span, speed, pass_step(i, "back"))
            steps += tape(-span, 0.0, self.transfer_rad_s, pass_step(i, "ret"))
        return JointCommandSequence(name=f"calibrate {joint}: gravity and friction sweeps", joint_names=(joint,), steps=tuple(steps))

    # ------------------------------------------------------------------ reading the run (pure)

    def cruise_window(self, speed: float) -> tuple[float, float]:
        """(start, end) seconds into a sweep leg of the part the fit may read: the commanded cruise, less its first
        `cruise_skip` share. WHY the command's clock and not the measured speed: picking rows by how fast the joint went would
        select on the very friction being measured (friction_id.cruise_window's WHY)."""
        distance = 2.0 * self.span_deg * DEG
        ramp = min(self.accel_s, distance / speed / 2.0)
        cruise = distance / speed - ramp
        return ramp + self.cruise_skip * cruise, ramp + cruise


@dataclass(frozen=True)
class SweepLeg:
    """One constant-speed leg of a calibration pass, as the encoder and the drive saw it (joint frame, SI).

    `angle_rad` / `effort_nm` per row; `speed_rad_s` the leg's mean measured speed (signed, joint frame)."""

    pass_index: int
    leg: str
    commanded_rad_s: float
    speed_rad_s: float
    t_s: tuple[float, ...]
    angle_rad: tuple[float, ...]
    effort_nm: tuple[float, ...]


def _bounds(run: Any) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    steps = list(run.steps)
    end = float(run.states[-1].header.stamp)
    for k, (start, name) in enumerate(steps):
        out.setdefault(str(name), (float(start), float(steps[k + 1][0]) if k + 1 < len(steps) else end))
    return out


def sweep_legs(plan: CalibratePendulum, run: Any, joint: str, *, zero_offset_rad: float, joint_sign: float = 1.0,
               band_share: float = 0.5) -> tuple[SweepLeg, ...]:
    """The cruise of every pass's `out` and `back` leg, inside the same angle band both ways (within `band_share` x span of
    the bottom). WHY the same band both ways (friction_id._sweep's WHY): skipping only the start of each leg leaves the way
    out over one half and the way back over the other, so gravity's slope would correlate with the direction.

    Raises ValueError naming the leg when a leg has too few rows (the run ended early, or the joint did not follow)."""
    import numpy as np  # noqa: PLC0415

    if run is None or not getattr(run, "states", None):
        raise ValueError("no run to read: the calibration sweeps never ran")
    order = tuple(run.states[0].name)
    if joint not in order:
        raise ValueError(f"the run has no joint {joint!r} (it has {list(order)})")
    j = order.index(joint)
    bounds = _bounds(run)
    stamps = np.array([float(s.header.stamp) for s in run.states])
    board = np.array([float(s.position[j]) for s in run.states])
    velocity = np.array([float(s.velocity[j]) if s.velocity is not None else math.nan for s in run.states])
    effort = np.array([float(s.effort[j]) if s.effort is not None else math.nan for s in run.states])
    angle = joint_sign * board + zero_offset_rad
    band = band_share * plan.span_deg * DEG
    legs = []
    for i, speed in enumerate(plan.speeds_rad_s):
        start, end = plan.cruise_window(speed)
        for leg in ("out", "back"):
            name = pass_step(i, leg)
            if name not in bounds:
                raise ValueError(f"the run never reached {name!r} (it ended {getattr(run, 'status', '?')})")
            begin = bounds[name][0]
            rows = (stamps >= begin + start) & (stamps <= begin + end) & (np.abs(angle) <= band) & np.isfinite(effort)
            if rows.sum() < 5:
                raise ValueError(f"{name}: only {int(rows.sum())} rows inside +-{math.degrees(band):.1f} deg at cruise")
            legs.append(SweepLeg(i, leg, speed if leg == "out" else -speed, float(joint_sign * np.nanmean(velocity[rows])),
                                 tuple(stamps[rows].tolist()), tuple(angle[rows].tolist()), tuple((joint_sign * effort[rows]).tolist())))
    return tuple(legs)


__all__ = ["APPROACH", "CalibratePendulum", "PASS", "SweepLeg", "pass_step", "sweep_legs"]
