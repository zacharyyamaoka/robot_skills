"""Find roughly where a hanging pendulum joint's bottom is, from a SMALL probe about where it rests: so the homing sweep that
follows can be small too.

    centre = CentrePendulum()
    sequence = centre(joint)                                  # pure: hang limp, then +-probe_deg slow up and down about the rest
    run = run_sequence(hw, sequence)
    found = centre.estimate(run, joint, gravity_nm=4.2)       # pure: CentreEstimate(rest_rad, bottom_rad, ...), board frame

WHY (Milestone 2 wave 4, the real CAN 11 joint, 2026-12-11): `HomePendulumBottom` sweeps +-20 deg about where the joint hangs,
because a limp joint rests anywhere inside its friction band (asin(friction / gravity): 10.9 deg on CAN 11), so only a wide
window is sure to hold the bottom. The real joint is proven quiet only within +-10 deg of the bottom. A probe of +-probe_deg about
the rest, up and down at the same slow speed, gives the mean torque there, which is gravity alone (friction is odd in speed):
G sin(rest - bottom). With the description's nominal G that places the bottom to within |rest - bottom| x (G error / G), a
fraction of a degree, and the homing sweep then runs +-9 deg about that estimate.

What it cannot do: be the zero. The estimate leans on the nominal gravity; the sweep's zero crossing (which needs no gravity
value) is the zero. Board frame throughout (joint sign +1 assumed: the estimate is only a centre for the next sweep).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any

DEG = math.pi / 180.0
CENTRE_HANG = "centre hang"
CENTRE_START = "centre start"
CENTRE_UP = "centre up"
CENTRE_DOWN = "centre down"
CENTRE_RETURN = "centre return"


@dataclass(frozen=True)
class CentreEstimate:
    ok: bool
    rest_rad: float                     # where the probe's two legs were, mean (board frame)
    bottom_rad: float                   # the estimated bottom (board frame)
    gravity_torque_nm: float            # the mean of the up and down legs' torque: gravity alone at the rest
    friction_nm: float                  # half their difference
    reason: str


@dataclass(frozen=True)
class CentrePendulum:
    """Settings (degrees and seconds where a person reads them).

    - `probe_deg`: the probe runs this far either side of the rest. WHY 1.5: enough travel that both legs are well past
      breakaway for their middle half, and the joint never goes more than 1.5 deg past where it already hangs.
    - `speed_deg_s`: the two measured legs. `move_speed_deg_s`: the moves to the start and back.
    - `max_effort_nm`: the cap on every powered command. `stiffness_nm_rad` / `damping_nm_s_rad`: the PD on every powered
      command (None: the board's own).
    - `keep_share`: the middle share of each leg (in time) the estimate reads: its ends are the speed ramps.
    - settle: as HomePendulumBottom's hang (position measure, robot_msgs Settled)."""

    probe_deg: float = 1.5
    speed_deg_s: float = 1.0
    move_speed_deg_s: float = 3.0
    max_effort_nm: float = 4.0
    stiffness_nm_rad: float | None = None
    damping_nm_s_rad: float | None = None
    keep_share: float = 0.5
    settle_speed_deg_s: float = 0.05
    settle_dwell_s: float = 1.0
    settle_timeout_s: float = 60.0
    track_deg: float = 3.0

    def __post_init__(self) -> None:
        for name in ("probe_deg", "speed_deg_s", "move_speed_deg_s", "max_effort_nm", "settle_dwell_s", "track_deg"):
            value = float(getattr(self, name))
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"CentrePendulum.{name} must be finite and positive, got {value!r}")
        if not 0.0 < self.keep_share <= 1.0:
            raise ValueError(f"CentrePendulum.keep_share must be in (0, 1], got {self.keep_share!r}")

    # ---------------------------------------------------------------- the plan (pure)

    def __call__(self, joint: str) -> Any:
        from robot_msgs.control import JointCommandSequence  # noqa: PLC0415
        from robot_msgs.control.helpers import hold, limp, move_by, step  # noqa: PLC0415
        from robot_msgs.control.joint_command import Settled  # noqa: PLC0415
        from robot_msgs.control.primitives import Condition  # noqa: PLC0415

        cap = float(self.max_effort_nm)
        gains = {"stiffness": self.stiffness_nm_rad, "damping": self.damping_nm_s_rad}
        probe = self.probe_deg * DEG

        def move(distance: float, speed_deg_s: float, name: str) -> list:
            return move_by(joint, distance, speed_deg_s * DEG, cap, tolerance=self.track_deg * DEG, name=name, **gains)

        settled = Condition((Settled(joints=(joint,), speed=self.settle_speed_deg_s * DEG, dwell=self.settle_dwell_s,
                                     measure="position"),), timeout=self.settle_timeout_s, name=CENTRE_HANG)
        return JointCommandSequence(name=f"centre {joint}: a small probe about where it hangs", steps=[
            step("Hang limp until settled", limp(joint), [settled]),
            step("Probe slowly up and down about the rest, holding position",
                 hold(joint, cap, **gains), move(-probe, self.move_speed_deg_s, CENTRE_START),
                 move(2.0 * probe, self.speed_deg_s, CENTRE_UP), move(-2.0 * probe, self.speed_deg_s, CENTRE_DOWN),
                 move(probe, self.move_speed_deg_s, CENTRE_RETURN)),
        ])

    # ---------------------------------------------------------------- the estimate (pure)

    def estimate(self, run: Any, joint: str, *, gravity_nm: float) -> CentreEstimate:
        """The bottom from the probe's two legs, with the nominal gravity torque at horizontal `gravity_nm`."""
        nan = math.nan
        if run is None or not getattr(run, "states", None):
            return CentreEstimate(False, nan, nan, nan, nan, "the probe never ran")
        if getattr(run, "status", "done") != "done":
            why = getattr(getattr(run, "result", None), "reason", "") or run.status
            return CentreEstimate(False, nan, nan, nan, nan, f"the probe ended {run.status}: {why}")
        order = tuple(run.states[0].name)
        j = order.index(joint)
        stamps = [float(s.header.stamp) for s in run.states]
        begins: dict[str, float] = {}
        for start, name in run.steps:
            begins.setdefault(str(name), float(start))
        later = sorted(begins.values()) + [stamps[-1] + 1.0]
        legs = {}
        for name in (CENTRE_UP, CENTRE_DOWN):
            if name not in begins:
                return CentreEstimate(False, nan, nan, nan, nan, f"the probe never reached {name!r}")
            begin = begins[name]
            end = min(t for t in later if t > begin)
            cut = 0.5 * (1.0 - self.keep_share) * (end - begin)
            rows = [s for s, t in zip(run.states, stamps) if begin + cut <= t <= end - cut]
            if len(rows) < 5:
                return CentreEstimate(False, nan, nan, nan, nan, f"{name}: too few readings ({len(rows)})")
            legs[name] = (sum(float(s.position[j]) for s in rows) / len(rows), sum(float(s.effort[j]) for s in rows) / len(rows))
        (q_up, tau_up), (q_down, tau_down) = legs[CENTRE_UP], legs[CENTRE_DOWN]
        rest = 0.5 * (q_up + q_down)
        gravity_torque = 0.5 * (tau_up + tau_down)
        friction = 0.5 * (tau_up - tau_down)
        if not (math.isfinite(gravity_nm) and gravity_nm > 0.0):
            return CentreEstimate(False, rest, nan, gravity_torque, friction, f"no usable nominal gravity ({gravity_nm!r})")
        ratio = gravity_torque / gravity_nm
        if abs(ratio) >= 1.0:
            return CentreEstimate(False, rest, nan, gravity_torque, friction,
                                  f"the probe's gravity torque {gravity_torque:.3f} N.m is over the nominal {gravity_nm:.3f}")
        bottom = rest - math.asin(ratio)
        return CentreEstimate(True, rest, bottom, gravity_torque, friction,
                              f"rests {math.degrees(rest - bottom):+.2f} deg from the estimated bottom (gravity {gravity_torque:+.3f} "
                              f"N.m, friction {friction:.3f} N.m at {self.speed_deg_s:g} deg/s)")

    def replace(self, **changes: Any) -> CentrePendulum:
        return dataclasses.replace(self, **changes)


__all__ = ["CENTRE_DOWN", "CENTRE_HANG", "CENTRE_RETURN", "CENTRE_START", "CENTRE_UP", "CentreEstimate", "CentrePendulum"]
