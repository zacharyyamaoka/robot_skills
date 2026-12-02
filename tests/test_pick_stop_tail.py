"""A stop tail (pick_loop/stop_tail.py): the deceleration to rest that lets a trajectory be cut while the arm moves.

WHY it exists (pick stack redo, ruling R16, 2026-12-02): the pick trees hand the joint trajectory controller a pick in
two parts, the pick up to the top of the lift and the place from there on, so that an empty hand stops at the top and
is never carried to the bin (Zach, 2026-12-02: report and wait is safe because every trajectory handed over is safe to
finish). A planner whose pick blends through the top (bam_pick_worlds' tapes move at 0.15 to 0.23 rad/s there) leaves
no place to cut at rest, and a first part that simply ends while moving cannot be handed over at all: past its end the
controller commands zero velocity, so it refuses the second part as discontinuous. The stop tail is the answer: the
first part goes on past the cut with a short deceleration ALONG THE TRAJECTORY'S OWN PATH to rest.

What is pinned here, on a synthetic two-joint swing and on robot_controllers' real JointTrajectoryController:
- `stop_tail`: starts on the trajectory's own sample, stays on its path, never moves a joint faster than the
  trajectory does at the same place, slows down without a jump, and ends at exactly zero velocity;
- `with_stop_tail`: the cut. Its two parts keep the trajectory's samples and count time the way the controller's
  clock does, so the controller plays a held hand-over as the uncut trajectory, bit for bit, on every tick through and
  past the cut; with no hand-over it decelerates along the path to rest and holds;
- the same holds, to rounding, for a trajectory sampled off the control grid and cut between two samples;
- the module is pure: robot_msgs types in and out, and it never imports the controller or the tree engine.
"""

from __future__ import annotations

import itertools
import subprocess
import sys

import numpy as np
import pytest

from robot_msgs.sensor import JointState
from robot_msgs.trajectory import JointTrajectory

JOINTS = ("shoulder", "elbow")
DT = 0.002  # the control period, s
SWING_S = 3.0
TAIL_PERIODS = 100  # 0.2 s


def swing(sample_dt: float = DT, *, accelerations: bool = False, channel: bool = False) -> JointTrajectory:
    """Rest to rest in SWING_S seconds along a curved path in joint space: elbow = 0.5 * sin(2 * shoulder).

    The shoulder never turns back, so where on the path a pose lies can be read from its shoulder angle alone. Time is
    counted as planners count it, `row * sample_dt`.
    """
    times = np.arange(int(round(SWING_S / sample_dt)) + 1) * sample_dt
    fraction = times / SWING_S
    progress = 10 * fraction**3 - 15 * fraction**4 + 6 * fraction**5
    progress_rate = (30 * fraction**2 - 60 * fraction**3 + 30 * fraction**4) / SWING_S
    progress_accel = (60 * fraction - 180 * fraction**2 + 120 * fraction**3) / SWING_S**2
    shoulder, shoulder_rate, shoulder_accel = 1.2 * progress, 1.2 * progress_rate, 1.2 * progress_accel
    elbow = 0.5 * np.sin(2 * shoulder)
    elbow_rate = np.cos(2 * shoulder) * shoulder_rate
    elbow_accel = np.cos(2 * shoulder) * shoulder_accel - 2 * np.sin(2 * shoulder) * shoulder_rate**2
    velocities = np.stack([shoulder_rate, elbow_rate], axis=1)
    velocities[0] = velocities[-1] = 0.0
    return JointTrajectory(
        joint_names=JOINTS, t=times, positions=np.stack([shoulder, elbow], axis=1), velocities=velocities,
        accelerations=np.stack([shoulder_accel, elbow_accel], axis=1) if accelerations else None,
        channels={"tilt": 0.3 * shoulder} if channel else {},
    )


def clock_times(count: int, dt: float = DT) -> np.ndarray:
    """What the controller's clock reads on its first `count` ticks: 0, then one more `dt` each tick."""
    return np.array(list(itertools.accumulate([dt] * (count - 1), initial=0.0)))


def path_time_of(trajectory: JointTrajectory, shoulder: np.ndarray) -> np.ndarray:
    """When the trajectory itself is at each shoulder angle (it never turns back, so this is one time each)."""
    return np.interp(shoulder, trajectory.positions[:, 0], trajectory.t)


def on_trajectory(trajectory: JointTrajectory, name: str, path_time: np.ndarray) -> np.ndarray:
    """The trajectory's own `name` array at those times, linear between its samples: (N, joints)."""
    array = trajectory[name]
    return np.stack([np.interp(path_time, trajectory.t, array[:, joint]) for joint in range(array.shape[1])], axis=1)


# ------------------------------------------------------------------------------------------------ the tail alone


def test_the_tail_starts_on_the_trajectorys_sample_and_ends_at_rest():
    from robot_skills.pick_loop.stop_tail import stop_tail

    trajectory, row = swing(), 500  # 1.0 s in: the arm moves at about 0.6 rad/s
    tail = stop_tail(trajectory, row * DT, periods=TAIL_PERIODS, dt_s=DT)
    assert isinstance(tail, JointTrajectory) and tail.joint_names == JOINTS
    assert len(tail) == TAIL_PERIODS + 1, "one sample per control period, the trajectory's own sample first"
    assert np.array_equal(tail.t, clock_times(TAIL_PERIODS + 1)), (
        "the tail's clock starts at 0 and adds one period a sample"
    )
    assert np.array_equal(tail.positions[0], trajectory.positions[row]), (
        "the tail does not start on the trajectory's sample"
    )
    assert np.array_equal(tail.velocities[0], trajectory.velocities[row]), (
        "the tail does not start at the trajectory's velocity"
    )
    assert np.array_equal(tail.velocities[-1], np.zeros(2)), (
        f"the tail ends at {tail.velocities[-1]} rad/s, not at rest"
    )
    assert np.abs(trajectory.velocities[row]).max() > 0.3, "this test needs a moving start"


def test_the_tail_stays_on_the_trajectorys_own_path_and_only_ever_slows_down():
    from robot_skills.pick_loop.stop_tail import stop_tail

    trajectory, row = swing(), 500
    tail = stop_tail(trajectory, row * DT, periods=TAIL_PERIODS, dt_s=DT)
    path_time = path_time_of(trajectory, tail.positions[:, 0])
    off_path = np.abs(tail.positions - on_trajectory(trajectory, "positions", path_time)).max()
    assert off_path < 1e-12, f"a tail sample lies {off_path:.3g} rad off the trajectory's own path"
    advance = np.diff(path_time)  # how far along the trajectory each control period goes, s
    assert path_time[0] == trajectory.t[row]
    assert np.all(advance >= 0.0), "the tail goes backwards along the path"
    assert np.all(np.diff(advance) <= 1e-12), (
        "the tail speeds up again somewhere: each period must advance no further than the one before"
    )
    assert advance[0] <= DT + 1e-12, (
        "the tail's first period goes further along the path than the trajectory itself does"
    )
    assert advance[-1] < 0.05 * DT, "the tail is still going along the path in its last period"
    travelled = path_time[-1] - path_time[0]
    assert 0.25 * TAIL_PERIODS * DT < travelled < 0.75 * TAIL_PERIODS * DT, (
        f"the tail covers {travelled:.4f} s of the trajectory in {TAIL_PERIODS * DT:.1f} s: a deceleration from full "
        "speed to rest covers a good part of that, never all of it"
    )


def test_no_joint_moves_faster_in_the_tail_than_the_trajectory_does_at_the_same_place():
    from robot_skills.pick_loop.stop_tail import stop_tail

    trajectory, row = swing(), 500
    tail = stop_tail(trajectory, row * DT, periods=TAIL_PERIODS, dt_s=DT)
    there = on_trajectory(trajectory, "velocities", path_time_of(trajectory, tail.positions[:, 0]))
    factor = tail.velocities / there  # the tail's speed as a fraction of the trajectory's at the same place
    assert np.abs(factor[:, 0] - factor[:, 1]).max() < 1e-9, (
        "the joints slow down by different factors: the tail leaves the path's direction"
    )
    speed = factor[:, 0]
    assert speed[0] == 1.0 and speed[-1] == 0.0
    assert np.all(speed <= 1.0 + 1e-12) and np.all(speed >= 0.0), (
        "a joint moves faster than the trajectory does there, or backwards"
    )
    drop = -np.diff(speed)
    assert np.all(drop >= -1e-12), "the speed along the path rises again inside the tail"
    assert drop.max() <= 2.0 / TAIL_PERIODS, (
        f"one control period takes off {drop.max():.3f} of the speed; spread over {TAIL_PERIODS} periods no period "
        f"should take more than {2.0 / TAIL_PERIODS:.3f}"
    )
    assert drop[0] < 0.2 * drop.max() and drop[-1] < 0.2 * drop.max(), "the deceleration starts or ends with a jump"


def test_the_tails_positions_are_its_velocities_integrated():
    from robot_skills.pick_loop.stop_tail import stop_tail

    trajectory = swing()
    tail = stop_tail(trajectory, 500 * DT, periods=TAIL_PERIODS, dt_s=DT)
    stepped = np.diff(tail.positions, axis=0)
    integrated = (tail.velocities[:-1] + tail.velocities[1:]) / 2 * DT
    assert np.abs(stepped - integrated).max() < 2e-6, (
        "the tail's position steps are not its velocities times the period"
    )


def test_a_tail_longer_than_what_is_left_of_the_trajectory_rests_on_its_last_sample():
    from robot_skills.pick_loop.stop_tail import stop_tail

    trajectory = swing()
    row = len(trajectory) - 40  # 0.08 s before the end: 0.1 s of path would be needed
    tail = stop_tail(trajectory, row * DT, periods=TAIL_PERIODS, dt_s=DT)
    assert np.all(tail.positions[:, 0] <= trajectory.positions[-1, 0]), "the tail went past the end of the trajectory"
    assert np.array_equal(tail.positions[-1], trajectory.positions[-1])
    at_the_end = np.all(tail.positions == trajectory.positions[-1], axis=1)
    assert at_the_end.sum() > 5 and np.array_equal(tail.velocities[at_the_end], np.zeros((at_the_end.sum(), 2))), (
        "the tail still commands a velocity while it sits on the trajectory's last sample"
    )


def test_a_tail_from_a_sample_at_rest_holds_that_sample():
    from robot_skills.pick_loop.stop_tail import stop_tail

    trajectory = swing()
    tail = stop_tail(trajectory, 0.0, periods=10, dt_s=DT)
    assert np.array_equal(tail.positions, np.repeat(trajectory.positions[:1], 11, axis=0))
    assert np.array_equal(tail.velocities, np.zeros((11, 2)))


def test_the_tail_carries_accelerations_and_channels_when_the_trajectory_has_them():
    from robot_skills.pick_loop.stop_tail import stop_tail

    trajectory = swing(accelerations=True, channel=True)
    tail = stop_tail(trajectory, 500 * DT, periods=TAIL_PERIODS, dt_s=DT)
    path_time = path_time_of(trajectory, tail.positions[:, 0])
    assert set(tail.channels) == {"tilt"}
    tilt_there = np.interp(path_time, trajectory.t, trajectory.channels["tilt"])
    assert np.abs(tail.channels["tilt"] - tilt_there).max() < 1e-12, (
        "a channel is not the trajectory's own at the same place on the path"
    )
    assert tail.accelerations is not None and tail.accelerations.shape == tail.positions.shape
    assert np.array_equal(tail.accelerations[0], trajectory.accelerations[500])
    assert np.array_equal(tail.accelerations[-1], np.zeros(2))
    measured = np.gradient(tail.velocities, DT, axis=0)[1:-1]
    assert np.abs(tail.accelerations[1:-1] - measured).max() < 0.05, (
        "the tail's accelerations are not the slope of its velocities"
    )
    plain = stop_tail(swing(), 500 * DT, periods=TAIL_PERIODS, dt_s=DT)
    assert plain.accelerations is None and not plain.channels
    assert np.array_equal(plain.positions, tail.positions) and np.array_equal(plain.velocities, tail.velocities)


def test_what_the_tail_refuses_it_refuses_in_words():
    from robot_skills.pick_loop.stop_tail import stop_tail

    trajectory = swing()
    with pytest.raises(ValueError, match="at least one control period"):
        stop_tail(trajectory, 1.0, periods=0, dt_s=DT)
    for bad_period in (0.0, -DT, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="control period"):
            stop_tail(trajectory, 1.0, periods=10, dt_s=bad_period)
    for outside in (-0.01, SWING_S + 0.01):
        with pytest.raises(ValueError, match="not on the trajectory"):
            stop_tail(trajectory, outside, periods=10, dt_s=DT)
    without_velocities = JointTrajectory(joint_names=JOINTS, t=trajectory.t, positions=trajectory.positions)
    with pytest.raises(ValueError, match="velocities"):
        stop_tail(without_velocities, 1.0, periods=10, dt_s=DT)
    with_effort = trajectory.replace(effort=np.ones_like(trajectory.positions))
    with pytest.raises(ValueError, match="effort"):
        stop_tail(with_effort, 1.0, periods=10, dt_s=DT)


def test_the_tail_is_a_pure_function_of_its_arguments():
    from robot_skills.pick_loop.stop_tail import stop_tail

    trajectory = swing(accelerations=True, channel=True)
    before = {name: trajectory[name].copy() for name in ("t", "positions", "velocities", "accelerations", "tilt")}
    first = stop_tail(trajectory, 1.0, periods=TAIL_PERIODS, dt_s=DT)
    second = stop_tail(trajectory, 1.0, periods=TAIL_PERIODS, dt_s=DT)
    for name, array in before.items():
        assert np.array_equal(trajectory[name], array), f"stop_tail changed the trajectory's {name}"
    for name in ("t", "positions", "velocities", "accelerations", "tilt"):
        assert np.array_equal(first[name], second[name])


# ------------------------------------------------------------------------------------------------ the cut


def test_the_cut_keeps_the_trajectorys_samples_and_counts_time_as_the_controllers_clock_does():
    from robot_skills.pick_loop.stop_tail import stop_tail, with_stop_tail

    trajectory, row = swing(), 500
    cut = with_stop_tail(trajectory, row * DT, periods=TAIL_PERIODS, dt_s=DT)
    primary, remainder = cut.primary, cut.remainder
    # the first part: the trajectory up to the cut, then the tail
    assert len(primary) == row + 1 + TAIL_PERIODS
    assert np.array_equal(primary.positions[: row + 1], trajectory.positions[: row + 1])
    assert np.array_equal(primary.velocities[: row + 1], trajectory.velocities[: row + 1])
    tail = stop_tail(trajectory, row * DT, periods=TAIL_PERIODS, dt_s=DT)
    assert np.array_equal(primary.positions[row:], tail.positions)
    assert np.array_equal(primary.velocities[row:], tail.velocities)
    assert np.array_equal(primary.velocities[-1], np.zeros(2)), "the first part does not end at rest"
    assert np.array_equal(primary.t, clock_times(len(primary))), (
        "the first part's sample times are not the controller's clock values (0, then one more period each tick), "
        "so the controller would interpolate around its samples instead of landing on them"
    )
    # where to hand over, and how long the tail runs if nobody does
    assert cut.at_s == primary.t[row], "the hand-over time is not the first part's own sample time at the cut"
    assert abs(cut.at_s - row * DT) < 1e-9
    assert cut.tail_s == pytest.approx(TAIL_PERIODS * DT, abs=1e-9) and cut.tail_s == primary.t[-1] - cut.at_s
    # the second part: the trajectory from the cut on, on its own clock, then one sample at rest
    rows_left = len(trajectory) - row
    assert len(remainder) == rows_left + 1
    assert np.array_equal(remainder.positions[:rows_left], trajectory.positions[row:])
    assert np.array_equal(remainder.velocities[:rows_left], trajectory.velocities[row:])
    assert np.array_equal(remainder.t, clock_times(rows_left + 1)), (
        "the second part's clock does not start at 0 and add one period a sample"
    )
    assert np.array_equal(remainder.positions[-1], trajectory.positions[-1])
    assert np.array_equal(remainder.velocities[-1], np.zeros(2)), "the second part's last sample is not at rest"
    assert primary.joint_names == remainder.joint_names == JOINTS


def test_the_cut_refuses_a_time_that_is_not_inside_the_trajectory():
    from robot_skills.pick_loop.stop_tail import with_stop_tail

    trajectory = swing()
    for outside in (0.0, -0.5, SWING_S, SWING_S + 1.0):
        with pytest.raises(ValueError, match="not inside"):
            with_stop_tail(trajectory, outside, periods=10, dt_s=DT)


# ------------------------------------------------------------------------------------------- on the real controller


def controller_at_rest(position: np.ndarray):
    """robot_controllers' JointTrajectoryController with every cell's submit checks on (ruling R3), built the way a
    cell builds it (ruling R15): on a one-sample hold, ticked once, so it is done before the first control period."""
    from robot_controllers.controllers.joint_trajectory import JointTrajectoryConfig, JointTrajectoryController

    hold = JointTrajectory(joint_names=JOINTS, t=np.array([0.0]), positions=position[None], velocities=np.zeros((1, 2)))
    config = JointTrajectoryConfig(continuity_tol_rad=2e-3, continuity_tol_rad_s=2e-2, start_tolerance_rad=0.05)
    controller = JointTrajectoryController(hold, config)
    controller.tick(JointState(name=JOINTS, position=position, velocity=np.zeros(2)), DT)
    assert controller.status == "done"
    return controller


def fly(primary: JointTrajectory, *, ticks: int, hand_over: tuple[JointTrajectory, float] | None = None):
    """What the controller commands on each of `ticks` control periods: `primary` from rest, and, when `hand_over`
    is (trajectory, at_s), that trajectory submitted for `at_s` on the period whose controller step reaches it.

    Returns (positions, velocities, the controller's answers to the submits, the controller)."""
    state = JointState(name=JOINTS, position=primary.positions[0], velocity=np.zeros(2))
    controller = controller_at_rest(primary.positions[0])
    answers = [controller.submit(primary, at_s=None, name="pick", measured=state)]
    positions, velocities = [], []
    for _ in range(ticks):
        due = hand_over is not None and len(answers) == 1 and controller.active_name == "pick"
        if due and controller.clock_s + DT + 1e-9 >= hand_over[1]:
            answers.append(controller.submit(hand_over[0], at_s=hand_over[1], name="place"))
        command, _ = controller.tick(state, DT)
        positions.append(np.array(command.position))
        velocities.append(np.array(command.velocity))
    return np.array(positions), np.array(velocities), answers, controller


def first_difference(wanted: np.ndarray, got: np.ndarray) -> str:
    rows = np.flatnonzero((wanted != got).any(axis=1))
    if len(rows) == 0:
        return "no row differs"
    largest = np.abs(wanted - got).max()
    return f"{len(rows)} of {len(wanted)} ticks differ, first tick {rows[0]}, largest difference {largest:.3g}"


def test_a_trajectory_cut_while_moving_cannot_be_handed_over_without_a_tail():
    """The reason for the tail. `cut_at` (bt_functions) cuts where it is told; when the arm still moves there, the
    controller refuses the second part: past the first part's end it would be commanding zero velocity."""
    from robot_skills.pick_loop.bt_functions import cut_at
    from robot_skills.pick_loop.stop_tail import with_stop_tail

    trajectory, row = swing(), 500
    head, rest = cut_at(trajectory, row * DT)
    _, _, answers, _ = fly(head, ticks=row + 5, hand_over=(rest, row * DT))
    assert [answer.accepted for answer in answers] == [True, False]
    assert answers[1].reason == "discontinuous_velocity"
    cut = with_stop_tail(trajectory, row * DT, periods=TAIL_PERIODS, dt_s=DT)
    _, _, answers, _ = fly(cut.primary, ticks=row + 5, hand_over=(cut.remainder, cut.at_s))
    assert [(answer.accepted, answer.reason) for answer in answers] == [(True, ""), (True, "")]


@pytest.mark.parametrize("row", [500, 501, 1234])
def test_the_controller_plays_a_held_hand_over_as_the_uncut_trajectory_bit_for_bit(row):
    from robot_skills.pick_loop.stop_tail import with_stop_tail

    trajectory = swing()
    cut = with_stop_tail(trajectory, row * DT, periods=TAIL_PERIODS, dt_s=DT)
    hold = 25  # control periods flown after the trajectory's last sample
    positions, velocities, answers, controller = fly(cut.primary, ticks=len(trajectory) + hold,
                                                     hand_over=(cut.remainder, cut.at_s))
    assert [(answer.accepted, answer.reason) for answer in answers] == [(True, ""), (True, "")]
    wanted_positions = np.vstack([trajectory.positions, np.repeat(trajectory.positions[-1:], hold, axis=0)])
    wanted_velocities = np.vstack([trajectory.velocities, np.zeros((hold, 2))])
    assert np.array_equal(positions, wanted_positions), (
        "the commanded positions are not the trajectory's samples on every tick through and past the cut: "
        + first_difference(wanted_positions, positions)
    )
    assert np.array_equal(velocities, wanted_velocities), (
        "the commanded velocities are not the trajectory's samples on every tick: "
        + first_difference(wanted_velocities, velocities)
    )
    assert controller.status == "done" and controller.active_name == "place"


def test_with_no_hand_over_the_controller_decelerates_along_the_path_to_rest_and_holds():
    from robot_skills.pick_loop.stop_tail import with_stop_tail

    trajectory, row = swing(), 500
    cut = with_stop_tail(trajectory, row * DT, periods=TAIL_PERIODS, dt_s=DT)
    ticks = row + 1 + TAIL_PERIODS + 50
    positions, velocities, answers, controller = fly(cut.primary, ticks=ticks)
    assert [answer.accepted for answer in answers] == [True]
    assert np.array_equal(positions[: row + 1], trajectory.positions[: row + 1]), (
        "up to the cut the arm does not follow the trajectory"
    )
    assert np.array_equal(velocities[: row + 1], trajectory.velocities[: row + 1])
    end = row + TAIL_PERIODS  # the tick of the tail's last sample
    assert np.array_equal(positions[: end + 1], cut.primary.positions), (
        "after the cut the arm does not follow the tail, sample for sample"
    )
    assert np.array_equal(velocities[: end + 1], cut.primary.velocities)
    # along the path, slowing down, never a step in velocity larger than the tail's own samples make
    path_time = path_time_of(trajectory, positions[:, 0])
    off_path = np.abs(positions - on_trajectory(trajectory, "positions", path_time)).max()
    assert off_path < 1e-12, f"the arm left the trajectory's path by {off_path:.3g} rad while stopping"
    largest_step_in_the_tail = np.abs(np.diff(cut.primary.velocities[row:], axis=0)).max(axis=0)
    largest_step_commanded = np.abs(np.diff(velocities[row:], axis=0)).max(axis=0)
    assert np.all(largest_step_commanded <= largest_step_in_the_tail), (
        f"the commanded velocity stepped by {largest_step_commanded} rad/s in one tick; the tail's own samples step by "
        f"at most {largest_step_in_the_tail}"
    )
    speed_at_the_cut = np.abs(trajectory.velocities[row]).max()
    assert largest_step_commanded.max() < 0.05 * speed_at_the_cut, (
        "the arm lost more than a twentieth of its speed in one tick"
    )
    # at rest at the tail's end, and held there
    assert np.array_equal(velocities[end:], np.zeros((ticks - end, 2))), "the arm is not at rest after the tail"
    assert np.array_equal(positions[end:], np.repeat(cut.primary.positions[-1:], ticks - end, axis=0)), (
        "the arm does not hold where the tail ended"
    )
    assert controller.status == "done" and controller.active_name == "pick"
    assert positions[-1, 0] < trajectory.positions[row + TAIL_PERIODS, 0], (
        "the arm went as far as the trajectory would have: it did not slow down"
    )


def test_a_trajectory_sampled_off_the_control_grid_and_cut_between_samples_still_hands_over():
    """A planner's own sample period (here 5 ms against a 2 ms control period): the controller interpolates between
    samples whatever is done, so "bit for bit" is not on offer; the hand-over must still be accepted and the commands
    must be those of the uncut trajectory to rounding."""
    from robot_skills.pick_loop.stop_tail import with_stop_tail

    trajectory = swing(sample_dt=0.005)
    at_s = 1.0013  # between the samples at 1.000 s and 1.005 s, and not on a control period either
    cut = with_stop_tail(trajectory, at_s, periods=TAIL_PERIODS, dt_s=DT)
    assert cut.at_s == pytest.approx(at_s, abs=1e-12)
    boundary = trajectory.resample([at_s])
    assert np.allclose(cut.remainder.positions[0], boundary.positions[0], atol=1e-15)
    ticks = int(SWING_S / DT) + 30
    uncut_positions, uncut_velocities, _, _ = fly(trajectory, ticks=ticks)
    positions, velocities, answers, controller = fly(cut.primary, ticks=ticks, hand_over=(cut.remainder, cut.at_s))
    assert [(answer.accepted, answer.reason) for answer in answers] == [(True, ""), (True, "")]
    assert np.abs(positions - uncut_positions).max() < 1e-12, "a held hand-over does not follow the uncut trajectory"
    moving = slice(0, int(SWING_S / DT) - 2)  # the last sample's velocity is where the two differ by design (see below)
    assert np.abs(velocities[moving] - uncut_velocities[moving]).max() < 1e-9
    assert controller.status == "done"
    # with no hand-over: along the path to rest
    positions, velocities, _, controller = fly(cut.primary, ticks=int(at_s / DT) + TAIL_PERIODS + 40)
    assert np.array_equal(velocities[-20:], np.zeros((20, 2))) and controller.status == "done"
    path_time = path_time_of(trajectory, positions[:, 0])
    off_path = np.abs(positions - on_trajectory(trajectory, "positions", path_time)).max()
    assert off_path < 1e-6, f"the arm left the trajectory's path by {off_path:.3g} rad while stopping"


def test_the_sample_at_rest_after_the_second_part_lets_the_last_sample_be_commanded_as_it_is():
    """A planner's last sample often carries a residual velocity (bam_pick_worlds' tapes: 4e-5 to 1.5e-4 rad/s). The
    controller commands zero velocity on the tick that reaches a trajectory's end, so without one more sample at
    rest the last sample's own velocity is never commanded, and a held hand-over is not the trajectory tick for tick."""
    from robot_skills.pick_loop.stop_tail import with_stop_tail

    trajectory = swing()
    residual = np.array([4e-5, -4e-5])
    velocities = trajectory.velocities.copy()
    velocities[-1] = residual
    trajectory = trajectory.replace(velocities=velocities)
    cut = with_stop_tail(trajectory, 500 * DT, periods=TAIL_PERIODS, dt_s=DT)
    _, commanded, _, _ = fly(cut.primary, ticks=len(trajectory) + 3, hand_over=(cut.remainder, cut.at_s))
    last = len(trajectory) - 1
    assert np.array_equal(commanded[last], residual), (
        "the trajectory's last sample was not commanded with its own velocity"
    )
    assert np.array_equal(commanded[last + 1 :], np.zeros((3, 2))), "the arm is not held at rest from the next tick on"


# ------------------------------------------------------------------------------------------------ layering


def test_importing_the_stop_tail_leaves_the_controller_and_the_tree_engine_out():
    code = ("import sys; import robot_skills.pick_loop.stop_tail; "
            "bad = [module for module in sys.modules if module.split('.')[0] in ('robot_controllers', 'robot_bt')]; "
            "print(bad); sys.exit(1 if bad else 0)")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
