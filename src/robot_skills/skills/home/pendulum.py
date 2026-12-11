"""Home a joint with no hard stops that hangs under gravity (the CAN 11 pendulum) at its bottom, friction cancelled.

    home = HomePendulumBottom()                          # or Home.for_robot(rd, config, parameters)
    sequence = home(rd, config, parameters)              # pure: a robot_msgs JointCommandSequence
    run = run_sequence(hw, sequence)                     # robot_msgs.control's one generic executor, on any backend
    result = homing_result(run.result)                   # homed, and result.zero = {joint: the bottom before the define}

The sequence (robot_sdk reports/skill-types-and-pendulum-homing-2026-11-28.html, section 3):

1. Hang limp until settled: the start is inside the friction band (|q - bottom| <= asin(friction / gravity), 9.3 deg on CAN 11).
2. Hold and sweep slowly up through the bottom and back down, sampling torque against angle (`Condition(sample=...)`). The mean of
   the two curves is gravity alone (friction is odd in velocity); its zero is the bottom.
3. The cross-check: lift, wait still, go limp, wait settled, from both sides at two lifts, recording each release and rest.
4. `ZeroCrossing` (a robot_msgs primitive): the sweep's zero, the releases' zero (a swing model: plain averaging is off by up to
   0.7 deg, robot_msgs.control.zero_crossing's WHY), agreement within `agree_deg`, then a define so the bottom reads
   `bottom_reads_rad`. A disagreement aborts the sequence, named: the run's result is the homing result.

WHY every move is relative (move_by) and nothing absolute: before homing, the joint's frame is whatever the board woke up with. The
sweep runs from where the pendulum hangs, each lift from where the last release came to rest; both are inside the friction band, so
the same relative moves cover the bottom from any start.

WHY limp and not brake for the releases: sim2real's MuJoCo backend refuses a brake command (it writes maximum_torque 0), and limp is
what "release" means on the rig.

WHY the sequence ends limp (with releases): the define is the last thing it does, with nothing after it that could act on the old
frame. A pendulum hangs at its bottom limp anyway.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .base import Home

if TYPE_CHECKING:
    from robot_msgs.control import JointCommandSequence

DEG = math.pi / 180.0

HANG = "hang"
SWEEP_START = "sweep start"
SWEEP_UP = "sweep up"
SWEEP_DOWN = "sweep down"
SWEEP_RETURN = "sweep return"
DEFINE = "define the bottom"
TAG_UP, TAG_DOWN = "sweep:up", "sweep:down"
RELEASE_TAGS = ("release:+:released", "release:+:rest", "release:-:released", "release:-:rest")


def release_steps(lift_deg: float, side: int) -> tuple[str, str, str]:
    """The (lift, still, settle) step names of one release."""
    tag = f"release {'+' if side > 0 else '-'}{lift_deg:g}"
    return f"{tag} lift", f"{tag} still", f"{tag} settle"


@dataclass(frozen=True)
class HomePendulumBottom(Home):
    """Home one joint with no hard stops, hanging under gravity, at its bottom. Settings (degrees and seconds where a person reads
    them; the sequence is SI):

    - `sweep_deg`: the sweep runs this far either side of where the joint hangs. The hang is inside the friction band, so the window
      holds the bottom with sweep_deg - band to spare (20 - 9.3 deg on CAN 11). WHY 20, not 25: at 3 N.m the drive saturates near
      29 deg from the bottom (gravity 4.66 sin q + friction 0.75), and a saturated sample says nothing about gravity.
    - `speed_deg_s`: the sweep's speed. WHY 2 deg/s: slow enough that inertia is nothing and friction sits at its slow-speed level on
      both passes, so it cancels in the mean.
    - `move_speed_deg_s`: repositioning (to the sweep start, back, each lift).
    - `max_effort_nm`: the cap on every powered command. WHY 3 N.m: the cap CAN 11's tapes run at, under its 4 N.m board schedule.
    - `release_deg`: the lifts for the cross-check, each released once per side (measured from the last rest). WHY 20 and 28: with a
      rest anywhere in the band they release 10-30 deg from the bottom, where every release swings through it once (the model's range).
    - `agree_deg`: the releases' bottom must agree with the sweep's within it. None: no releases, no cross-check (a frictionless,
      undamped joint never settles after a release).
    - `settle_speed_deg_s`, `settle_dwell_s`, `settle_timeout_s`: Settled = slower than the speed for the dwell.
    - `settle_measure`: how Settled judges "slower" (robot_msgs Settled.measure). WHY "position" (the first real run, CAN 11,
      2026-11-30, homing_agent run real1129a): the pendulum hung dead still (0.011 deg peak to peak for 60 s) but the board's
      per-tick velocity is white noise of sigma 0.33 deg/s, 6.6x the 0.05 deg/s settle speed, so a per-tick test never held for
      the 1 s dwell and the hang timed out. Judged on the position's spread over the dwell (0.05 deg = 9 encoder counts) the same
      hang settles in one dwell, and the bound on how far a "settled" rest can still be creeping is the same 0.05 deg/s.
    - `track_deg`: a move is done within this of its target (Reached). WHY 10: a position hold sags under gravity by up to the cap
      over the board's kp (3 / 31.8 N.m/rad = 5.4 deg on CAN 11).
    - `trim_deg`: sweep travel dropped at each end (the ramp's start and turn-around), `zero_window_deg`: the half-width of the line
      fitted through the zero (robot_msgs zero_crossing.sweep_zero's WHY), `min_swing_deg`: a release that moved less did not swing.
    - `bottom_reads_rad`: what the bottom reads once defined. None: measure the bottom and define nothing, so the board's
      frame never changes and the zero goes to a homed record instead (`result.zeros[joint].zero` is the bottom in the
      board's frame). WHY (commissioning_agent PEP 0001, sim2real PEP 0002): the bring-up keeps the zero in the per-unit
      homed record, and the CAN 11 door does not redefine the board's frame.
    - `hang`: start by hanging limp until settled. False: hold where it is (a lossless joint never settles limp; it must already
      hang within sweep_deg of its bottom)."""

    sweep_deg: float = 20.0
    speed_deg_s: float = 2.0
    move_speed_deg_s: float = 5.0
    max_effort_nm: float = 3.0
    release_deg: tuple[float, ...] = (20.0, 28.0)
    agree_deg: float | None = 0.5
    settle_speed_deg_s: float = 0.05
    settle_dwell_s: float = 1.0
    settle_timeout_s: float = 60.0
    settle_measure: str = "position"
    track_deg: float = 10.0
    trim_deg: float = 3.0
    zero_window_deg: float = 8.0
    min_swing_deg: float = 1.0
    bottom_reads_rad: float | None = 0.0
    hang: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "release_deg", tuple(float(v) for v in self.release_deg))
        for name in ("sweep_deg", "speed_deg_s", "move_speed_deg_s", "max_effort_nm", "settle_speed_deg_s", "settle_dwell_s",
                     "settle_timeout_s", "track_deg", "zero_window_deg"):
            value = float(getattr(self, name))
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"HomePendulumBottom.{name} must be finite and positive, got {value!r}")
        if self.settle_measure not in ("position", "velocity"):
            raise ValueError(f"HomePendulumBottom.settle_measure must be 'position' or 'velocity', got {self.settle_measure!r}")
        if self.agree_deg is not None and not self.agree_deg > 0.0:
            raise ValueError(f"HomePendulumBottom.agree_deg must be positive or None, got {self.agree_deg!r}")
        if self.agree_deg is not None and not self.release_deg:
            raise ValueError("HomePendulumBottom: a cross-check (agree_deg) needs release_deg")
        if self.trim_deg * 2.0 >= self.sweep_deg * 2.0:
            raise ValueError("HomePendulumBottom.trim_deg leaves no sweep")

    # ---------------------------------------------------------------- auto-configure

    @classmethod
    def fits(cls, description: Any, config: Any, parameters: Any = None) -> bool:
        """One joint that hangs under gravity: the copy's servo states a positive gravity torque."""
        try:
            joints = config.joints.names
        except (AttributeError, KeyError, TypeError):
            return False
        return len(joints) == 1 and servo_values(description, parameters).get("gravity_nm", 0.0) > 0.0

    @classmethod
    def configure(cls, description: Any, config: Any, parameters: Any = None) -> HomePendulumBottom:
        """The defaults; on a copy whose friction and damping are both zero, no limp hang and no releases (neither would ever settle)."""
        values = servo_values(description, parameters)
        lossless = values.get("frictionloss_nm", 0.0) <= 0.0 and values.get("damping_nm_s_rad", 0.0) <= 0.0
        return cls(agree_deg=None, hang=False) if lossless else cls()

    # ---------------------------------------------------------------- the plan (pure)

    def __call__(self, description: Any, config: Any, parameters: Any = None) -> JointCommandSequence:
        from robot_msgs.control import JointCommandSequence  # noqa: PLC0415  WHY lazy: skill.py's module WHY
        from robot_msgs.control.helpers import hold, limp, move_by, step, wait, wait_until  # noqa: PLC0415
        from robot_msgs.control.joint_command import Settled  # noqa: PLC0415
        from robot_msgs.control.primitives import Command, Condition, Record, ZeroCrossing  # noqa: PLC0415

        names = tuple(config.joints.names)
        if len(names) != 1:
            raise ValueError(f"HomePendulumBottom homes one joint; {getattr(config, 'name', '')!r} has {list(names)}")
        joint = names[0]
        cap, track = float(self.max_effort_nm), self.track_deg * DEG
        sweep, slow, fast = self.sweep_deg * DEG, self.speed_deg_s * DEG, self.move_speed_deg_s * DEG

        def settled(name: str, record: str | None = None) -> list:
            return [Condition((Settled(joints=(joint,), speed=self.settle_speed_deg_s * DEG, dwell=self.settle_dwell_s,
                                       measure=self.settle_measure),),
                              timeout=self.settle_timeout_s, record=Record(joint, record) if record else None, name=name)]

        def still(name: str, record: str) -> list:
            # WHY a short, looser Settled before a release: release from rest, so each release starts from where it is recorded
            [condition] = wait_until(Settled(joints=(joint,), speed=0.5 * DEG, dwell=0.3, measure=self.settle_measure),
                                     timeout=self.settle_timeout_s, name=name)
            return [dataclasses.replace(condition, record=Record(joint, record))]

        def move(distance: float, speed: float, name: str, sample: str | None = None) -> list:
            command, condition = move_by(joint, distance, speed, cap, tolerance=track, name=name)
            return [command, dataclasses.replace(condition, sample=Record(joint, sample)) if sample else condition]

        steps: list = [
            step("Hang limp until settled: the start is inside the friction band", limp(joint), settled(HANG)) if self.hang
            else step("Hold where it hangs", hold(joint, cap), wait(self.settle_dwell_s, name=HANG)),
            step("Sweep up through the bottom and back down, slowly, holding position",
                 hold(joint, cap), move(-sweep, fast, SWEEP_START), move(2.0 * sweep, slow, SWEEP_UP, sample=TAG_UP),
                 move(-2.0 * sweep, slow, SWEEP_DOWN, sample=TAG_DOWN), move(sweep, fast, SWEEP_RETURN)),
        ]
        if self.agree_deg is not None:
            for lift in self.release_deg:
                for side in (1, -1):
                    lifted, at_rest, landed = release_steps(lift, side)
                    released, rest = RELEASE_TAGS[0:2] if side > 0 else RELEASE_TAGS[2:4]
                    steps.append(step(f"Release from {'+' if side > 0 else '-'}{lift:g} deg: the cross-check",
                                      hold(joint, cap), move(side * lift * DEG, fast, lifted), still(at_rest, released), limp(joint),
                                      settled(landed, rest)))
        zero = ZeroCrossing(joint, TAG_UP, TAG_DOWN, define=self.bottom_reads_rad, window=self.zero_window_deg * DEG,
                            trim=self.trim_deg * DEG, saturated=0.97 * cap,
                            releases=RELEASE_TAGS if self.agree_deg is not None else (),
                            agree=None if self.agree_deg is None else self.agree_deg * DEG, min_swing=self.min_swing_deg * DEG)
        steps.append(step("Define the bottom", [Command((), reduce=zero, name=DEFINE)]))
        return JointCommandSequence(name=f"home {joint} at its bottom", steps=steps)


# -------------------------------------------------------------------- pure helpers


def servo_values(description: Any, parameters: Any = None) -> dict[str, float]:
    """The servo's numbers for this copy: the description's integrated_servo priors, overlaid by `parameters` (a mapping of
    {name or instance.name: value}, {instance: {name: value}}, or anything carrying such a `.parameters`). Duck-typed, so a
    skill reads a sim2real description or twin without importing sim2real."""
    values: dict[str, Any] = {}
    for component in getattr(description, "components", None) or ():
        if getattr(component, "type", None) == "integrated_servo":
            values.update(dict(getattr(component, "parameters", None) or {}))
    source = getattr(parameters, "parameters", parameters)
    if isinstance(source, Mapping):
        for key, value in source.items():
            if isinstance(value, Mapping):
                values.update({str(k).split(".")[-1]: v for k, v in value.items()})
            else:
                values[str(key).split(".")[-1]] = value
    out = {}
    for key, value in values.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            out[key] = number
    return out


def ripple_aware_bottom(run: Any, joint: str, ripple_per_rad: tuple[float, ...], *, near_rad: float, trim_rad: float) -> float:
    """The bottom from the homing sweep's two slow legs, reading a rotor ripple beside gravity (board frame; nan if it cannot).

    torque = c1 sin(q - near) + c2 cos(q - near) + f sign(v) + sum_k (a_k sin(k q) + b_k cos(k q)), every row of both legs with
    `trim_rad` of travel dropped at each end; the bottom is near + atan2(-c2, c1). WHY (Milestone 2, 2026-12-11): on the twin that
    reproduces the real CAN 11 joint's rotor ripple (sim2real PEP 0004: 5 cycles per rotor turn, up to 0.21 N.m) the sweep's
    ZeroCrossing, a line through the mean curve's zero, read the bottom up to 0.41 deg off (gate 0.1 deg): the ripple is a torque
    at the crossing that a line cannot tell from gravity. Fitted per run, its phase is free. Symmetric friction is the sign(v)
    column; an asymmetry would still read as a bottom shift, exactly as it does for ZeroCrossing (a small sweep cannot split them)."""
    import numpy as np  # noqa: PLC0415

    states = list(getattr(run, "states", None) or [])
    if not states or not ripple_per_rad:
        return math.nan
    j = tuple(states[0].name).index(joint)
    stamps = [float(s.header.stamp) for s in states]
    begins: dict[str, float] = {}
    for start, name in getattr(run, "steps", ()):
        begins.setdefault(str(name), float(start))
    later = sorted(begins.values()) + [stamps[-1] + 1.0]
    q, tau, sign = [], [], []
    for name, direction in ((SWEEP_UP, 1.0), (SWEEP_DOWN, -1.0)):
        if name not in begins:
            return math.nan
        begin = begins[name]
        end = min(t for t in later if t > begin)
        leg = [s for s, t in zip(states, stamps) if begin <= t < end]
        if len(leg) < 20:
            return math.nan
        positions = [float(s.position[j]) for s in leg]
        lo, hi = min(positions) + trim_rad, max(positions) - trim_rad
        for s, p in zip(leg, positions):
            if lo <= p <= hi:
                q.append(p)
                tau.append(float(s.effort[j]))
                sign.append(direction)
    if len(q) < 20:
        return math.nan
    q_arr, tau_arr = np.asarray(q), np.asarray(tau)
    columns = [np.sin(q_arr - near_rad), np.cos(q_arr - near_rad), np.asarray(sign)]
    for k in ripple_per_rad:
        columns += [np.sin(k * q_arr), np.cos(k * q_arr)]
    theta, *_ = np.linalg.lstsq(np.column_stack(columns), tau_arr, rcond=None)
    return float(near_rad + math.atan2(-theta[1], theta[0]))


__all__ = ["HomePendulumBottom", "release_steps", "ripple_aware_bottom", "servo_values"]
