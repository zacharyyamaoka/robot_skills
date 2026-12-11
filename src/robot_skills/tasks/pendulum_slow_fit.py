"""Fit a pendulum joint's gravity and low-speed friction from the slow sweeps (`skills/calibrate/pendulum_slow.py`).

    legs = sweep_legs(plan, run, joint, zero_offset_rad=z, band_share=plan.band_share)
    fit = fit_slow_sweep(legs)
    fit.gravity_nm, fit.coulomb_nm, fit.viscous_nm_s_rad, fit.offset_nm     # with 95 % intervals beside each
    fit.friction_at(speed_rad_s)                                             # the friction torque a move at that speed meets

The model, at constant speed (board torque; `q` the joint angle from the zero the legs were read in):

    torque = G sin(q) + offset + sign(v) (Fc + Fv |v|)

- `G`, `Fc`, `Fv` come from sim2real's bench feed-forward estimator (`sim2real.fit.feedforward.fit`) with the regressor
  [sin q, cos q]: its theta is (G cos b, -G sin b) for a bottom at angle b, i.e. gravity G sin(q - b), plus one Coulomb and one
  net viscous term. One pass (a speed, out and back) is one run and one held-out group; every row carries its leg's mean speed.
- WHERE THE ESTIMATOR DOES NOT FIT THE DATA: it has ONE Coulomb term per drive, so friction that differs by direction has no
  column there. It does not need one inside a small sweep: within +-10 deg, cos q is 1 to 1.5 %, so the cos column is a
  constant, and a constant torque offset is exactly what a direction asymmetry (Fc+ - Fc-) / 2 adds. So the offset is ONE
  number that a small sweep cannot split into "the bottom is b off the zero" and "friction is stronger one way":
  `offset_nm` = -G sin(b) + (Fc+ - Fc-) / 2. Both readings are given (`bottom_shift_rad` with symmetric friction;
  `coulomb_positive_nm` / `coulomb_negative_nm` with the bottom at the zero). A feed-forward built from either is the same
  torque inside the sweep. Telling them apart needs a wider swing (sin's curvature) or a homed zero.
- The intervals are the estimator's (the covariance scaled by the residual's variance). Rows of one leg are not independent
  (the PD's ripple is slower than a sample), so read them as a lower bound; the spread over repeated runs is the honest one.

- ROTOR RIPPLE (`ripple_per_rad`, sim2real PEP 0004): a torque periodic in the rotor angle (cogging, commutation) that the
  sweep crosses a turn or two of reads partly as gravity, because inside +-6 deg sin q is a line and a ripple has a slope over
  any window shorter than a few periods. On the real CAN 11 joint a ripple at 5 cycles per rotor turn (7.2 deg of output, up to
  0.21 N.m, its phase moving from run to run) spread the landed fit's gravity 7.1 % over six runs. Each wavenumber given adds a
  sin and a cos column (cycles per output radian x 2 pi), fitted per run: its phase is free, so the zero it is read in does not
  matter. Gravity is still hypot of the first two columns.

Layer: tasks/ (the fit is sim2real's, imported when called; a skill never imports sim2real: tests/test_layers.py).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class SlowSweepFit:
    """What the slow sweeps found (SI, board torque). `*_ci95_*`: (lo, hi)."""

    gravity_nm: float                       # G: the gravity torque at horizontal
    gravity_ci95_nm: tuple[float, float]
    coulomb_nm: float                       # Fc: the constant part of friction, mean of the two directions
    coulomb_ci95_nm: tuple[float, float]
    viscous_nm_s_rad: float                 # Fv: net (it also holds the Stribeck slope at these speeds)
    viscous_ci95_nm_s_rad: tuple[float, float]
    offset_nm: float                        # the constant torque at the zero: -G sin(bottom shift) + asymmetry / 2
    offset_ci95_nm: tuple[float, float]
    bottom_shift_rad: float                 # the offset read as a bottom shift (symmetric friction): gravity = G sin(q - shift)
    coulomb_positive_nm: float              # the offset read as asymmetry (the bottom at the zero): friction moving +
    coulomb_negative_nm: float              # ... and moving -
    residual_nm: float                      # held-out systematic residual, leaving out one pass at a time
    residual_rms_nm: float                  # RMS of every row's residual at the fit
    rows: int
    speeds_rad_s: tuple[float, ...]         # the mean measured |speed| of each leg
    ripple_nm: tuple[tuple[float, float, float], ...] = ()   # (wavenumber per output rad, sin N.m, cos N.m) per ripple column pair

    def friction_at(self, speed_rad_s: float) -> float:
        """The friction torque (N.m, positive) a move at `speed_rad_s` meets, mean of the two directions."""
        return self.coulomb_nm + self.viscous_nm_s_rad * abs(speed_rad_s)

    def torque(self, angle_rad: float, speed_rad_s: float) -> float:
        """The model's torque at joint angle `angle_rad` moving at `speed_rad_s` (0: gravity and the offset's gravity
        reading only, i.e. G sin(q - bottom shift))."""
        gravity = self.gravity_nm * math.sin(angle_rad - self.bottom_shift_rad)
        if speed_rad_s == 0.0:
            return gravity
        return gravity + math.copysign(self.friction_at(speed_rad_s), speed_rad_s)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fit_slow_sweep(legs: Any, *, ripple_per_rad: tuple[float, ...] = ()) -> SlowSweepFit:
    """Gravity, the offset, and Coulomb + net viscous friction from sweep legs (`SweepLeg`: joint angle, board torque, the
    leg's mean speed). `ripple_per_rad`: wavenumbers (rad per output rad) of a position ripple fitted beside gravity (module
    docstring). Raises ValueError when the legs cannot carry the fit (one direction only, fewer than two speeds)."""
    import numpy as np  # noqa: PLC0415
    from robot_msgs.trajectory import JointTrajectory  # noqa: PLC0415
    from sim2real.fit import feedforward  # noqa: PLC0415

    legs = tuple(legs)
    passes = sorted({leg.pass_index for leg in legs})
    if len(passes) < 2:
        raise ValueError("the slow fit needs at least two speeds: one cannot tell the constant part of friction from the rest")
    measured = {}
    for index in passes:
        mine = [leg for leg in legs if leg.pass_index == index]
        t = np.concatenate([np.asarray(leg.t_s, float) for leg in mine])
        order = np.argsort(t, kind="stable")
        angle = np.concatenate([np.asarray(leg.angle_rad, float) for leg in mine])[order]
        effort = np.concatenate([np.asarray(leg.effort_nm, float) for leg in mine])[order]
        speed = np.concatenate([np.full(len(leg.t_s), leg.speed_rad_s) for leg in mine])[order]
        n = len(t)
        measured[f"pass {index}"] = JointTrajectory(t=t[order] - t[order][0], joint_names=("joint",), positions=angle.reshape(n, 1),
                                                    velocities=speed.reshape(n, 1), accelerations=np.zeros((n, 1)),
                                                    effort=effort.reshape(n, 1))

    waves = tuple(float(w) for w in ripple_per_rad)

    def regressor(q: Any) -> Any:
        q = np.asarray(q, float)
        columns = [np.sin(q), np.cos(q)]
        for w in waves:
            columns += [np.sin(w * q), np.cos(w * q)]
        return np.stack(columns, axis=-1)

    found = feedforward.fit(measured, regressor)
    a, b = float(found.theta[0]), float(found.theta[1])       # torque = a sin q + b cos q = G sin(q - shift) + ...
    (a_lo, a_hi), (b_lo, b_hi) = found.theta_ci95[0], found.theta_ci95[1]
    gravity = math.hypot(a, b)
    # WHY the interval of G is a's: b is at most a few percent of a inside the envelope, so dG = da to first order
    scale = gravity / a if a else 1.0
    coulomb, viscous = float(found.coulomb[0]), float(found.damping[0])
    angles = np.concatenate([np.asarray(leg.angle_rad, float) for leg in legs])
    efforts = np.concatenate([np.asarray(leg.effort_nm, float) for leg in legs])
    speeds = np.concatenate([np.full(len(leg.t_s), leg.speed_rad_s) for leg in legs])
    ripple = tuple((w, float(found.theta[2 + 2 * i]), float(found.theta[3 + 2 * i])) for i, w in enumerate(waves))
    model = a * np.sin(angles) + b * np.cos(angles) + np.sign(speeds) * coulomb + viscous * speeds
    for w, sin_nm, cos_nm in ripple:
        model = model + sin_nm * np.sin(w * angles) + cos_nm * np.cos(w * angles)
    return SlowSweepFit(
        gravity_nm=gravity, gravity_ci95_nm=(a_lo * scale, a_hi * scale),
        coulomb_nm=coulomb, coulomb_ci95_nm=tuple(found.coulomb_ci95[0]),
        viscous_nm_s_rad=viscous, viscous_ci95_nm_s_rad=tuple(found.damping_ci95[0]),
        offset_nm=b, offset_ci95_nm=(b_lo, b_hi),
        bottom_shift_rad=-math.atan2(b, a),
        coulomb_positive_nm=coulomb + b, coulomb_negative_nm=coulomb - b,
        residual_nm=float(found.residual_nm[0]), residual_rms_nm=float(np.sqrt(np.mean((efforts - model) ** 2))),
        rows=int(found.rows), speeds_rad_s=tuple(abs(float(leg.speed_rad_s)) for leg in legs), ripple_nm=ripple)


__all__ = ["SlowSweepFit", "fit_slow_sweep"]
