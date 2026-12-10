"""Hand-eye stops are entered from one side per joint, so an unmodelled backlash cannot scatter the stops (acceptance).

WHY (lane seed31, 2026-12-10): the setup-routines sim's seed 31 refused its hand-eye on "belt: felt minus seen belt3
+1.0 mm (limit 1 mm)". Neither suspect did it: touch_off's force ceiling never runs in the hand-eye world (its belt
touches are kinematic; seeds 7 11 23's hand-eye reports are bit-identical across every touch_off revision, and seed 31
reads +1.0246 mm with af0a604^'s touch_off too), and the lost stop r09 changes nothing (rendered back in, the fit
flags it and reads +1.0246 mm again). Refitting seed 31's own captures with parts of the hidden truth handed back:
knowing the 3-arcmin backlash at the stops takes the camera from 0.66 mm to 0.08 mm off and belt3 from +0.49 to +0.13 mm
(true contacts); knowing the joint zeros instead changes nearly nothing. The stops were entered from whichever side the
previous stop happened to be on (each joint's side averaged ~0 over the 36 stops), so every stop carried its own
+-half-gap error and the fit's camera absorbed their scatter. A unidirectional approach (ISO 230-2's, the standard cure for
backlash in a measurement) reads every stop in the same backlash state: a constant offset the fit absorbs like a zero.

The toy arm and camera are test_hand_eye_calibration's; the backlash is this file's: the true joints are the commanded ones
plus half a gap on the side each joint last moved toward (the hand-eye box's SimArm model).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from robot_msgs.control import Capture, JointCommandSequence

import test_hand_eye_calibration as toy
from robot_skills.skills.calibrate.hand_eye_fit import HandEyeView, fit_hand_eye
from robot_skills.skills.calibrate.hand_eye_stops import (
    APPROACH_RAD,
    APPROACH_SIDE,
    HandEyeStopPlan,
    hand_eye_stop_sequence,
    plan_hand_eye_stops,
)

# half the backlash gap per joint: 0.4 mm on the toy's x y z slides, 3 arcmin / 2 on its turns (the ruler's nominal gap)
HALF_GAP = np.array([0.0004, 0.0004, 0.0004] + [math.radians(3 / 60) / 2] * 3)
GAP = 2 * HALF_GAP
SPEED = 0.45     # hand_eye.MOVE_SPEED under the toy's 0.5 velocity limit
# the toy's z is a slide: its lowest stops sit 3 mm over the claw floor, so its z is entered from above (-z side); a
# deployment names its arm's sides the same way (HandEyeArm.approach_side)
SIDES = (1.0, 1.0, -1.0, 1.0, 1.0, 1.0)


def _sided_plan(sides=SIDES):
    from dataclasses import replace

    return plan_hand_eye_stops(replace(toy.toy_arm(), approach_side=sides), toy.MOUNT, toy.CAMERA_NOMINAL, toy.WORKSPACE,
                               intrinsics=toy.INTRINSICS)


def _flown(plan):
    """The arm's commanded targets in flying order, each tagged with the capture that follows it (or None)."""
    description = toy._description()
    sequence = hand_eye_stop_sequence(description, plan, "overhead", park=description.hand_eye_park)
    moves, pending = [], None
    for step in sequence.steps:
        message = step.message
        if isinstance(message, JointCommandSequence):
            command = message.steps[0]
            target = {c.joint: c.position for c in command.commands}
            pending = np.array([target[j] for j in toy.JOINTS], float)
            moves.append([pending, None])
        elif isinstance(message, Capture):
            moves[-1][1] = message.tag
    return description, [(q, tag) for q, tag in moves]


def _entries(plan):
    """Per stop: the last move into it (target minus where the arm came from)."""
    _, moves = _flown(plan)
    stops = {stop.name for stop in plan.stops}
    return {tag: q1 - q0 for (q0, _), (q1, tag) in zip(moves, moves[1:]) if tag in stops}


def test_every_stop_is_entered_moving_one_way_per_joint_by_more_than_the_gap():
    plan = _sided_plan()
    entries = _entries(plan)
    assert len(entries) == len(plan.stops)
    for tag, step in entries.items():
        assert np.all(np.abs(step) > GAP), (tag, step)     # every joint takes up its gap on the way in
        assert np.all(np.sign(step) == SIDES), (tag, np.sign(step))


def test_by_default_every_joint_enters_toward_the_stock_side():
    """The stock side (no approach_side named); a stop whose approach would dip under the claw floor or leave a limit is
    entered directly, as before - on the toy that is at most its two lowest grid stops, never a quiet majority."""
    plan = toy._plan()
    entries = _entries(plan)
    approached = [stop for stop in plan.stops if stop.approach is not None]
    assert len(approached) >= len(plan.stops) - 2, [s.name for s in plan.stops if s.approach is None]
    for stop in approached:
        step = entries[stop.name]
        assert np.all(np.sign(step) == APPROACH_SIDE), (stop.name, step)
        assert np.all(np.abs(step) >= APPROACH_RAD / 4 - 1e-12), (stop.name, step)


def test_an_approach_side_is_one_sign_per_joint():
    with pytest.raises(ValueError, match="approach_side"):
        _sided_plan((1.0, 1.0, 0.0, 1.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="approach_side"):
        _sided_plan((1.0, 1.0, 1.0))


def test_the_approach_moves_keep_the_claw_over_the_belt_and_the_joints_in_limits():
    plan = _sided_plan()
    _, moves = _flown(plan)
    lower, upper = np.asarray(toy.LOWER), np.asarray(toy.UPPER)
    for (q0, _), (q1, tag) in zip(moves, moves[1:]):
        assert np.all(q1 >= lower - 1e-9) and np.all(q1 <= upper + 1e-9), tag
        # the move as JointCommand.to flies it: each joint at the move speed until it arrives (hand_eye_stops._leg's model)
        delta = q1 - q0
        duration = float(np.max(np.abs(delta) / SPEED))
        for t in np.linspace(0.0, duration, 24):
            q = q0 + np.sign(delta) * np.minimum(np.abs(delta), SPEED * t)
            assert float(toy._belt_height(toy.floor_points(q)[0]).min()) >= toy.WORKSPACE.claw_floor_m - 1e-6, tag


def test_the_approach_survives_the_blackboard():
    plan = _sided_plan()
    again = HandEyeStopPlan.from_dict(plan.to_dict())
    assert [s.approach for s in again.stops] == [s.approach for s in plan.stops]
    assert all(s.approach is not None for s in plan.stops)


def _fly_with_backlash(plan, half_gap):
    """Each stop's picture through the TRUE joints (commanded + half_gap on the side each joint last moved toward), noise
    free, the tool pose on the commanded ones: what CollectHandEye records on an arm with backlash."""
    _, moves = _flown(plan)
    side = np.ones(6)
    views = []
    previous = moves[0][0]
    for index, (q, tag) in enumerate(moves):
        side = np.where(np.abs(q - previous) > 1e-12, np.sign(q - previous), side)
        previous = q
        if tag is None or tag == "belt":
            continue
        views.append(HandEyeView(name=tag, stamp=toy.NOW_S - 100.0 + index, tool_pose=toy.tool_frames(q)[0],
                                 corners_px=toy._corners(q + half_gap * side)))
    return fit_hand_eye(views, intrinsics=toy.INTRINSICS, mount=toy.MOUNT, camera_prior=toy._description().camera_prior)


def test_a_backlash_the_model_does_not_know_reads_every_stop_alike():
    """With every stop entered from one side the backlash is one constant offset: the stops still agree with each other
    as well as they do on an arm with no backlash (noise-free corners: the fit's own rms), and the camera moves by no
    more than that offset. Entered from mixed sides, each stop carries its own +-half-gap and the fit scatters."""
    plan = _sided_plan()
    clean = _fly_with_backlash(plan, np.zeros(6))
    worn = _fly_with_backlash(plan, HALF_GAP)
    assert clean.converged and worn.converged
    assert worn.fit_rms_px <= clean.fit_rms_px + 0.02, (worn.fit_rms_px, clean.fit_rms_px)
    moved_mm = 1e3 * float(np.linalg.norm(np.asarray(worn.camera)[:3, 3] - np.asarray(clean.camera)[:3, 3]))
    assert moved_mm <= 1e3 * float(np.linalg.norm(HALF_GAP[:3])) + 0.05, moved_mm
