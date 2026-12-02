"""A stop tail: the short deceleration to rest that lets a trajectory be cut where the arm is still moving.

The pick trees hand the joint trajectory controller a pick in two parts: the pick up to the top of the lift, and the
place from there on, handed over at the top only while the hand holds something. With an empty hand nothing is handed
over, the first part runs out and the arm waits at the top (Zach, 2026-12-02: report and wait is safe because every
trajectory handed over is safe to finish). That needs a first part that ends at rest.

A planner whose pick stops at the top gives one for free (`bt_functions.cut_at`). A planner whose pick blends through
the top does not, and its first part cannot simply end while moving: past a trajectory's end the controller commands
zero velocity, so it refuses the second part as discontinuous, held hand or not (measured on robot_controllers'
JointTrajectoryController, 2026-12-02). The stop tail is the first part going on past the cut:

    q(tau) = trajectory(cut + s(tau)),  ds/dtau falling from 1 to 0

- A held hand: the second part is handed over for exactly the cut, so the tail is replaced on the tick it would start
  and the arm flies the planner's trajectory, bit for bit.
- An empty hand: nothing is handed over and the arm slows down to rest inside the tail.

WHY along the trajectory's own path (pick stack redo, ruling R16, 2026-12-02): whoever cuts a trajectory often has the
samples and nothing else (bam_pick_worlds' executor gets a tape in drive space, with no limit table and no planner).
On its own path the tail stays on configurations the planner already checked, and no joint ever moves faster than
the trajectory does at the same place.

Pure functions: robot_msgs types in and out, no controller, no clock. Imports robot_msgs and numpy only.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
from robot_msgs.trajectory import JointTrajectory, concatenate

# Two times this close are the same sample: `bt_functions.cut_at`'s tolerance and the controller's own crossing
# tolerance (robot_controllers `_switching.CROSSING_TOLERANCE_S`).
TOLERANCE_S = 1e-9
# Per-sample arrays of a JointTrajectory the tail knows how to slow down. `effort` is refused (see `_check`).
ARRAYS = ("positions", "velocities", "accelerations")


@dataclass(frozen=True)
class StopTailCut:
    """A trajectory cut in two for a hand-over while the arm moves."""

    primary: JointTrajectory  # the trajectory up to the cut, then the stop tail: it ends at rest, safe to finish
    remainder: JointTrajectory  # the trajectory from the cut on, its clock 0 at the cut, then one sample at rest
    at_s: float  # the cut on the primary's clock: hand the remainder over for exactly this time
    tail_s: float  # how long the primary runs on after the cut when nothing is handed over


def clock_times(count: int, dt_s: float, start_s: float = 0.0) -> np.ndarray:
    """`count` times from `start_s`, each the one before plus `dt_s`: what the controller's clock reads tick by tick.

    WHY added up, never `row * dt_s` (measured 2026-12-02, a 16,400-sample trajectory at 1 kHz): the controller's
    clock adds the period every tick, and `row * dt_s` differs from that sum in the last bit on 16,382 of those rows.
    A sample time that is not exactly the clock's own value is interpolated around instead of landed on, and the
    commanded positions are then off the samples by about 1e-13 rad: harmless on an arm, fatal to "the same
    trajectory, bit for bit".
    """
    steps = itertools.repeat(float(dt_s), count - 1)
    return np.fromiter(itertools.accumulate(steps, initial=float(start_s)), dtype=np.float64, count=count)


def slow_down(fraction: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """How the tail slows down over `fraction` (0 to 1) of its length: (speed factor, path covered, factor's slope).

    The speed factor is a smoothstep from 1 down to 0. `path covered` is its integral, in units of the tail's length:
    a tail of 0.2 s covers 0.1 s of the trajectory. WHY a smoothstep and not a straight ramp: the deceleration starts
    and ends at zero, so neither end of the tail asks the drives for a step in acceleration. Its price is a peak
    deceleration 1.5 times the ramp's.
    """
    factor = 1.0 - 3.0 * fraction**2 + 2.0 * fraction**3
    covered = fraction - fraction**3 + fraction**4 / 2.0
    slope = -6.0 * fraction + 6.0 * fraction**2
    return factor, covered, slope


def stop_tail(trajectory: JointTrajectory, from_s: float, *, periods: int, dt_s: float) -> JointTrajectory:
    """The deceleration to rest along `trajectory`'s own path, from where it is at `from_s`.

    `from_s` is on the trajectory's own clock (0 = its first sample). The tail has `periods + 1` samples, one per
    control period `dt_s`, on its own clock from 0: the first is the trajectory at `from_s` (its own sample, bit for
    bit, when `from_s` is on one), the last is at exactly zero velocity. Every sample lies on the trajectory's path,
    with the trajectory's velocity there times a factor that falls smoothly from 1 to 0. A tail that would run past
    the trajectory's end rests on its last sample.

    From a sample at rest (every joint's velocity exactly zero there) the tail is a hold on that sample: nothing to
    slow down, so nothing moves, even where the trajectory goes on from that rest.

    Accelerations and channels come along when the trajectory has them (a channel is the trajectory's own value at
    the same place on the path). Raises ValueError for a trajectory without velocities or with feed-forward effort.
    """
    _check(trajectory, periods, dt_s)
    span_s = float(trajectory.t[-1] - trajectory.t[0])
    if not -TOLERANCE_S <= from_s <= span_s + TOLERANCE_S:
        raise ValueError(f"a stop tail from {from_s!r} s is not on the trajectory (0 to {span_s:.4f} s on its clock)")
    return _tail_from(trajectory, _time_at(trajectory, from_s), int(periods), float(dt_s))


def with_stop_tail(trajectory: JointTrajectory, at_s: float, *, periods: int, dt_s: float) -> StopTailCut:
    """`trajectory` cut at `at_s` (on its own clock, 0 = its first sample) for a hand-over while the arm moves.

    The primary is the trajectory up to the cut followed by its stop tail of `periods` control periods; the remainder
    is the trajectory from the cut on. Submit the primary, and for a held hand submit the remainder for exactly
    `StopTailCut.at_s` on the primary's clock. A cut between two samples gets an interpolated one, as `cut_at`'s.

    What makes the controller play a held hand-over as the uncut trajectory, bit for bit, on every tick (each
    measured, tests/test_pick_stop_tail.py): for a trajectory sampled on the control grid and cut on a sample,
    both parts count time the way the controller's clock does (`clock_times`), each from 0; and the remainder ends
    with one more sample at rest, one period after its last. WHY that sample: the controller commands zero velocity
    on the tick that reaches a trajectory's end, and a planner's last sample often carries a residual velocity
    (bam_pick_worlds' tapes: 4e-5 to 1.5e-4 rad/s) that the tick-for-tick loops it replaces did command.

    A trajectory sampled off the control grid is interpolated by the controller whatever is done, so there the two
    parts keep their own sample times and the hand-over matches the uncut trajectory to rounding.

    Raises ValueError when `at_s` is not strictly inside the trajectory.
    """
    _check(trajectory, periods, dt_s)
    relative = np.asarray(trajectory.t, dtype=float) - float(trajectory.t[0])
    if len(relative) < 2 or not TOLERANCE_S < at_s < float(relative[-1]) - TOLERANCE_S:
        span_s = float(relative[-1]) if len(relative) else 0.0
        raise ValueError(f"cannot cut a {span_s:.4f} s trajectory at {at_s!r} s: not inside it")
    row = _sample_row(trajectory, at_s)
    if row is not None:
        head, rest = trajectory[: row + 1], trajectory[row:]
    else:
        boundary = trajectory.resample([float(trajectory.t[0]) + at_s])
        after = int(np.searchsorted(relative, at_s, side="left"))
        head, rest = concatenate([trajectory[:after], boundary]), concatenate([boundary, trajectory[after:]])
    if row is not None and _on_control_grid(trajectory, dt_s):
        head_times, rest_times = clock_times(len(head), dt_s), clock_times(len(rest), dt_s)
    else:
        head_times = np.asarray(head.t, dtype=float) - float(head.t[0])
        rest_times = np.asarray(rest.t, dtype=float) - float(rest.t[0])
    cut_s = float(head_times[-1])
    tail = _tail_from(trajectory, float(head.t[-1]), int(periods), float(dt_s))
    primary = _joined(head, tail, first=1, times=np.concatenate([head_times, clock_times(periods + 1, dt_s, cut_s)[1:]]))
    remainder = _joined(rest, _at_rest(rest), first=0, times=np.append(rest_times, float(rest_times[-1]) + float(dt_s)))
    return StopTailCut(primary=primary, remainder=remainder, at_s=cut_s, tail_s=float(primary.t[-1]) - cut_s)


# ------------------------------------------------------------------------------------------------ internals


def _check(trajectory: JointTrajectory, periods: int, dt_s: float) -> None:
    if int(periods) != periods or periods < 1:
        raise ValueError(f"a stop tail takes at least one control period, got periods={periods!r}")
    if not (isinstance(dt_s, (int, float)) and math.isfinite(dt_s) and dt_s > 0.0):
        raise ValueError(f"the control period must be a positive number of seconds, got dt_s={dt_s!r}")
    if trajectory.velocities is None:
        raise ValueError("a stop tail needs the trajectory's velocities: they are what it brings to zero")
    if trajectory.effort is not None:
        # WHY refused, not scaled: the torque a slowed motion needs is not the old torque times a factor, it needs
        # the arm's dynamics (robot_msgs `JointTrajectory.time_scaled` drops effort for the same reason), and a tail
        # cannot drop it: its samples are appended to ones that carry it.
        raise ValueError("a stop tail cannot slow down feed-forward effort: that needs the arm's dynamics. "
                         "Cut a trajectory without effort, and add the feed-forward below the controller")


def _sample_row(trajectory: JointTrajectory, at_s: float) -> int | None:
    """The row of the sample at `at_s` on the trajectory's own clock, or None when `at_s` lies between samples."""
    relative = np.asarray(trajectory.t, dtype=float) - float(trajectory.t[0])
    row = min(int(np.searchsorted(relative, at_s - TOLERANCE_S, side="left")), len(relative) - 1)
    return row if abs(float(relative[row]) - at_s) <= TOLERANCE_S else None


def _time_at(trajectory: JointTrajectory, at_s: float) -> float:
    """`at_s` (own clock) on the trajectory's `t` axis: the sample's own time, bit for bit, when it is on one."""
    row = _sample_row(trajectory, at_s)
    return float(trajectory.t[row]) if row is not None else float(trajectory.t[0]) + float(at_s)


def _on_control_grid(trajectory: JointTrajectory, dt_s: float) -> bool:
    """Every sample is on a control period: sample `row` is `row` periods after the first."""
    relative = np.asarray(trajectory.t, dtype=float) - float(trajectory.t[0])
    return bool(np.all(np.abs(relative - np.arange(len(relative)) * float(dt_s)) <= TOLERANCE_S))


def _tail_from(trajectory: JointTrajectory, start_time: float, periods: int, dt_s: float) -> JointTrajectory:
    """The tail from `start_time`, a time on the trajectory's own `t` axis."""
    length_s = periods * dt_s
    factor, covered, slope = slow_down(np.arange(periods + 1) / periods)
    end_time = float(trajectory.t[-1])
    # WHY a hold from rest (ruling R21, 2026-12-02: "from rest the tail holds; the function returns the hold"): the
    # slow-down advances along the path by the path's own clock, so from a rest the trajectory leaves (a pick's
    # `gripped`) it would creep onto what comes next. A stop that moves an arm already at rest is no stop.
    at_rest = not np.any(trajectory.resample([start_time], extrapolate="clamp").velocities)
    path_times = np.full(periods + 1, start_time) if at_rest else np.minimum(start_time + length_s * covered, end_time)
    # WHY unique: the path times bunch up as the tail comes to rest (and repeat once it sits on the last sample),
    # and a robot_msgs trajectory's times must strictly increase.
    unique_times, row_of = np.unique(path_times, return_inverse=True)
    there = trajectory.resample(unique_times, extrapolate="clamp")
    # False once the tail sits on the trajectory's last sample, and everywhere in a hold: at rest there
    moving = (path_times < end_time) & (not at_rest)
    factor = np.where(moving, factor, 0.0)[:, None]
    velocities = there.velocities[row_of] * factor
    velocities[-1] = 0.0
    arrays = {"positions": there.positions[row_of], "velocities": velocities}
    if trajectory.accelerations is not None:
        # d/dtau of velocity(path) * factor: the trajectory's acceleration there scaled twice, plus the slowing itself
        slowing = np.where(moving, slope, 0.0)[:, None] / length_s
        arrays["accelerations"] = there.accelerations[row_of] * factor**2 + there.velocities[row_of] * slowing
        arrays["accelerations"][-1] = 0.0
    channels = {name: array[row_of] for name, array in there.channels.items()}
    return trajectory.replace(t=clock_times(periods + 1, dt_s), channels=channels, **arrays)


def _at_rest(trajectory: JointTrajectory) -> JointTrajectory:
    """One sample: the trajectory's last, at rest."""
    last = trajectory[len(trajectory) - 1 :]
    arrays = {name: np.zeros_like(last[name]) for name in ARRAYS[1:] if getattr(last, name) is not None}
    return last.replace(**arrays)


def _joined(first_part: JointTrajectory, second_part: JointTrajectory, *, first: int, times: np.ndarray) -> JointTrajectory:
    """`first_part` followed by `second_part` from its sample `first` on, at `times`."""
    arrays = {name: np.concatenate([first_part[name], second_part[name][first:]])
              for name in ARRAYS if getattr(first_part, name) is not None}
    channels = {name: np.concatenate([array, second_part.channels[name][first:]])
                for name, array in first_part.channels.items()}
    return first_part.replace(t=times, channels=channels, **arrays)


__all__ = ["TOLERANCE_S", "StopTailCut", "clock_times", "slow_down", "stop_tail", "with_stop_tail"]
