"""The calibration sweeps of a 1-DOF pendulum joint INSIDE the real joint's proven-quiet envelope: slow, small, soft.

    plan = SlowCalibratePendulum()                              # +-8 deg cruise at 3, 5 and 8 deg/s; 254.6 N.m/rad PD; 4 N.m cap
    sequence = plan(joint, zero_offset_rad=z, period_s=dt)      # pure: a robot_msgs JointCommandSequence
    run = run_sequence(hw, sequence)                            # robot_msgs.control's one executor, on any backend
    legs = sweep_legs(plan, run, joint, zero_offset_rad=z, band_share=plan.band_share)   # skills/calibrate/pendulum.py

The same sequence and step names as `CalibratePendulum` (pre, out, back, ret per speed), so `sweep_legs` reads it unchanged.
The fit is the task layer's (`robot_skills.tasks.pendulum_slow_fit.fit_slow_sweep`, on sim2real's feed-forward estimator).

WHY a second plan and not other numbers in the first (first real-board trial, 2026-12-10,
/archive/datasets/bam_rig/rack_2026-12-10/m2_can11_config/README.md): `CalibratePendulum` sweeps +-14 deg at 0.8 to 1.2 rad/s
on a 1500 N.m/rad PD, which the twin follows. The real CAN 11 joint limit-cycles at 700 N.m/rad and oscillates at 509; it is
quiet at 254.6 N.m/rad with 6.257 N.m.s/rad in moves within +-10 deg of the bottom at <= 10 deg/s. That envelope is checked
at build: a plan outside it is refused, never clipped.

WHY the envelope changes what is found: below 10 deg/s the drive is inside its Stribeck region (0.3 rad/s = 17 deg/s on
the twin of record), so there is no Coulomb plateau to read. A slow sweep finds the friction torque AT these speeds, which
is the friction a slow move and a hold meet, and what their feed-forward needs.

WHY each leg ramps its speed with a minimum-jerk blend and each transfer is a minimum-jerk move: the first plan's 0.12 s
trapezoid ramp is an acceleration step, which a 254.6 N.m/rad PD answers with a ring that outlasts a slow leg's start.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from robot_skills.skills.calibrate.pendulum import APPROACH, DEG, CalibratePendulum, pass_step

# The real joint's proven-quiet envelope (2026-12-10 gain ladder): angles from the bottom, joint speed, PD, torque cap.
ENVELOPE_DEG = 10.0
ENVELOPE_DEG_S = 10.0
ENVELOPE_STIFFNESS_NM_RAD = 254.648
ENVELOPE_CAP_NM = 4.0
MIN_JERK_PEAK = 1.875  # a minimum-jerk move's peak speed over its mean speed


def _blend(u: Any) -> Any:
    """The minimum-jerk blend s(u), 0 at u = 0 and 1 at u = 1, with zero slope and curvature at both ends."""
    return u**3 * (10.0 - 15.0 * u + 6.0 * u**2)


def _blend_integral(u: Any) -> Any:
    """The integral of the blend from 0 to u (1/2 at u = 1)."""
    return u**4 * (2.5 - 3.0 * u + u**2)


@dataclass(frozen=True)
class SlowCalibratePendulum(CalibratePendulum):
    """`CalibratePendulum` inside the real joint's envelope (degrees and seconds where a person reads them).

    - `span_deg`: each leg CRUISES from -span to +span about the bottom. `run_up_deg`: the extra angle each end of a leg uses
      to reach the speed, so a leg runs from -(span + run_up) to +(span + run_up). WHY 8 + 1.6: 9.6 deg, inside 10.
    - `speeds_deg_s`: the speed ladder, one pass each (out and back). WHY 3, 5, 8: three speeds under the 10 deg/s the joint
      was proven quiet at; a speed ratio of 2.7 is what separates the speed-dependent part of friction from the constant one.
    - `transfer_deg_s`: the PEAK speed of the minimum-jerk moves between legs.
    - `dwell_s`: still at the end of every tape. `cruise_skip`: the share of each cruise the fit drops at its start.
    - `band_share`: the share of the span, about the bottom, the fit reads both ways (hand it to `sweep_legs`). WHY 0.75:
      with a 0.1 cruise skip the way out starts reading at -6.4 deg and the way back at +6.4, so +-6 deg is covered both ways.
    - `stiffness_nm_rad`, `damping_nm_s_rad`: the board's PD on every tape: the kept rung of the real gain ladder.
    - `max_effort_nm`: the cap on every command.
    """

    span_deg: float = 8.0
    run_up_deg: float = 1.6
    speeds_deg_s: tuple[float, ...] = (3.0, 5.0, 8.0)
    transfer_deg_s: float = 8.0
    dwell_s: float = 0.5
    cruise_skip: float = 0.1
    band_share: float = 0.75
    stiffness_nm_rad: float = ENVELOPE_STIFFNESS_NM_RAD
    damping_nm_s_rad: float = 6.257
    max_effort_nm: float = ENVELOPE_CAP_NM
    follow_tolerance_deg: float = 1.0
    # the base class's speed fields, in rad/s, are derived from the degree fields above
    speeds_rad_s: tuple[float, ...] = ()
    transfer_rad_s: float = 0.0

    def __post_init__(self) -> None:
        speeds = tuple(float(v) for v in self.speeds_deg_s)
        object.__setattr__(self, "speeds_deg_s", speeds)
        object.__setattr__(self, "speeds_rad_s", tuple(v * DEG for v in speeds))
        object.__setattr__(self, "transfer_rad_s", float(self.transfer_deg_s) * DEG)
        super().__post_init__()
        if not (math.isfinite(self.run_up_deg) and self.run_up_deg > 0.0):
            raise ValueError(f"SlowCalibratePendulum.run_up_deg must be finite and positive, got {self.run_up_deg!r}")
        if not 0.0 < self.band_share <= 1.0:
            raise ValueError(f"SlowCalibratePendulum.band_share must be in (0, 1], got {self.band_share!r}")
        outside = []
        if self.span_deg + self.run_up_deg > ENVELOPE_DEG:
            outside.append(f"a leg reaches {self.span_deg + self.run_up_deg:g} deg from the bottom (limit {ENVELOPE_DEG:g})")
        if max(speeds) > ENVELOPE_DEG_S or self.transfer_deg_s > ENVELOPE_DEG_S:
            outside.append(f"a speed of {max(*speeds, self.transfer_deg_s):g} deg/s (limit {ENVELOPE_DEG_S:g})")
        if self.stiffness_nm_rad > ENVELOPE_STIFFNESS_NM_RAD + 1e-6:
            outside.append(f"a stiffness of {self.stiffness_nm_rad:g} N.m/rad (limit {ENVELOPE_STIFFNESS_NM_RAD:g})")
        if self.max_effort_nm > ENVELOPE_CAP_NM:
            outside.append(f"a cap of {self.max_effort_nm:g} N.m (limit {ENVELOPE_CAP_NM:g})")
        if outside:
            raise ValueError("SlowCalibratePendulum is outside the real joint's envelope: " + "; ".join(outside))

    # ------------------------------------------------------------------ the tapes (pure)

    def ramp_s(self, speed: float) -> float:
        """How long a leg takes to reach `speed` (rad/s): a minimum-jerk blend of the speed covers speed x ramp / 2."""
        return 2.0 * self.run_up_deg * DEG / speed

    def cruise_window(self, speed: float) -> tuple[float, float]:
        """(start, end) seconds into a sweep leg of the part the fit may read: the commanded cruise over +-span, less its
        first `cruise_skip` share (the command's clock, never the measured speed: CalibratePendulum.cruise_window's WHY)."""
        ramp = self.ramp_s(speed)
        cruise = 2.0 * self.span_deg * DEG / speed
        return ramp + self.cruise_skip * cruise, ramp + cruise

    def _tape(self, joint: str, t: Any, angle: Any, velocity: Any, *, zero_offset_rad: float, joint_sign: float) -> Any:
        import numpy as np  # noqa: PLC0415
        from robot_msgs.trajectory import ServoCommandTrajectory  # noqa: PLC0415

        ff = np.clip(self.gravity_feedforward_nm * np.sin(angle), -self.max_effort_nm, self.max_effort_nm)
        column = lambda a: np.asarray(a, float).reshape(-1, 1)  # noqa: E731
        n = len(t)
        return ServoCommandTrajectory(
            t=t, joint_names=(joint,), positions=column((angle - zero_offset_rad) / joint_sign),
            velocities=column(velocity / joint_sign), feedforward_effort=column(ff / joint_sign),
            stiffness=np.full((n, 1), self.stiffness_nm_rad), damping=np.full((n, 1), self.damping_nm_s_rad),
            max_effort=np.full((n, 1), self.max_effort_nm))

    def sweep_tape(self, joint: str, direction: float, speed: float, period_s: float, *, zero_offset_rad: float,
                   joint_sign: float = 1.0) -> Any:
        """One sweep leg in the board's frame: from -(span + run_up) to +(span + run_up) (`direction` +1; -1 the way back),
        the speed blended up over the run-up, constant over +-span, blended down, then `dwell_s` still."""
        import numpy as np  # noqa: PLC0415

        ramp = self.ramp_s(speed)
        cruise = 2.0 * self.span_deg * DEG / speed
        total = 2.0 * ramp + cruise
        t = np.arange(0.0, total + self.dwell_s + period_s / 2.0, period_s)
        moving = np.minimum(t, total)
        up = np.clip(moving / ramp, 0.0, 1.0)
        down = np.clip((moving - ramp - cruise) / ramp, 0.0, 1.0)
        v = speed * (_blend(up) - _blend(down))
        s = speed * (ramp * _blend_integral(up) + np.clip(moving - ramp, 0.0, cruise) + ramp * (down - _blend_integral(down)))
        v = np.where(t >= total, 0.0, v)
        reach = (self.span_deg + self.run_up_deg) * DEG
        angle = direction * (np.clip(s, 0.0, 2.0 * reach) - reach)
        return self._tape(joint, t, angle, direction * v, zero_offset_rad=zero_offset_rad, joint_sign=joint_sign)

    def transfer_tape(self, joint: str, start: float, end: float, period_s: float, *, zero_offset_rad: float,
                      joint_sign: float = 1.0) -> Any:
        """A rest-to-rest minimum-jerk move from joint angle `start` to `end` (rad) whose PEAK speed is `transfer_deg_s`,
        then `dwell_s` still. Never shorter than 0.5 s."""
        import numpy as np  # noqa: PLC0415

        distance = end - start
        total = max(MIN_JERK_PEAK * abs(distance) / self.transfer_rad_s, 0.5)
        t = np.arange(0.0, total + self.dwell_s + period_s / 2.0, period_s)
        u = np.clip(t / total, 0.0, 1.0)
        angle = start + distance * _blend(u)
        v = np.where(t >= total, 0.0, distance * 30.0 * u**2 * (1.0 - u) ** 2 / total)
        return self._tape(joint, t, angle, v, zero_offset_rad=zero_offset_rad, joint_sign=joint_sign)

    # ------------------------------------------------------------------ the plan (pure)

    def __call__(self, joint: str, *, zero_offset_rad: float, period_s: float, joint_sign: float = 1.0,
                 start_rad: float | None = None) -> Any:
        """The slow sweeps as one JointCommandSequence. `zero_offset_rad`: joint = sign x board + zero (the bottom is joint
        angle 0); `start_rad`: the joint angle it starts from (None: the bottom). A start outside the envelope is refused."""
        from robot_msgs.control import JointCommandSequence  # noqa: PLC0415
        from robot_msgs.control.helpers import follow  # noqa: PLC0415

        here = 0.0 if start_rad is None else float(start_rad)
        if abs(here) > ENVELOPE_DEG * DEG:
            raise ValueError(f"the joint starts {math.degrees(here):+.2f} deg from the bottom, outside the envelope "
                             f"(+-{ENVELOPE_DEG:g} deg): bring it to the bottom first")
        reach = (self.span_deg + self.run_up_deg) * DEG
        tolerance = self.follow_tolerance_deg * DEG
        frame = {"zero_offset_rad": float(zero_offset_rad), "joint_sign": float(joint_sign)}

        def step(trajectory: Any, name: str) -> list:
            return follow(trajectory, self.max_effort_nm, tolerance=tolerance, timeout=float(trajectory.t[-1]) + 3.0, name=name)

        steps: list = step(self.transfer_tape(joint, here, 0.0, period_s, **frame), APPROACH)
        for i, speed in enumerate(self.speeds_rad_s):
            steps += step(self.transfer_tape(joint, 0.0, -reach, period_s, **frame), pass_step(i, "pre"))
            steps += step(self.sweep_tape(joint, +1.0, speed, period_s, **frame), pass_step(i, "out"))
            steps += step(self.sweep_tape(joint, -1.0, speed, period_s, **frame), pass_step(i, "back"))
            steps += step(self.transfer_tape(joint, -reach, 0.0, period_s, **frame), pass_step(i, "ret"))
        return JointCommandSequence(name=f"calibrate {joint}: slow gravity and friction sweeps", joint_names=(joint,),
                                    steps=tuple(steps))


__all__ = ["ENVELOPE_CAP_NM", "ENVELOPE_DEG", "ENVELOPE_DEG_S", "ENVELOPE_STIFFNESS_NM_RAD", "SlowCalibratePendulum"]
