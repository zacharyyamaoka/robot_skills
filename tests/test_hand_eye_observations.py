"""One recording -> hand-eye observations function, shared by CollectHandEye (the BT leaf) and any offline refit.

WHY (Zach, 2026-12-03): a hand-eye fit uses where the arm ACTUALLY is, the encoders at each exposure, never the planned
target, so stiction (the arm stopping a fraction of a degree short) never leaks into the camera. The Codex review of
the hand-eye code asked for the leaf's views, belt-point thinning and capture-stamp packaging to be one callable,
so the BT and a replay cannot drift apart.

The recording here is made on purpose with the arm 0.3-0.5 deg (0.3-0.5 mm on the toy's slides) short of every
commanded stop, from the direction it came; the marker is rendered at the measured joints through a hidden true
camera. Frozen before the code. Reuses the acceptance file's toy arm.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from robot_msgs.control import Capture, CaptureRecord, Command, JointCommandSequence, Recording
from robot_msgs.fiducial import FiducialArray, FiducialDetection
from robot_msgs.sensor import JointState, PointCloud
from robot_msgs.std import Header

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_hand_eye_calibration as T  # noqa: E402

import robot_skills.skills.calibrate.hand_eye_fit as hand_eye_fit  # noqa: E402
from robot_skills.skills.calibrate.hand_eye_fit import HandEyeView, fit_hand_eye, thin_points, views_from_recording  # noqa: E402
from robot_skills.skills.calibrate.hand_eye_stops import hand_eye_stop_sequence  # noqa: E402
from robot_skills.skills.leaves import collect_hand_eye  # noqa: E402

SHORT_MIN, SHORT_MAX = 0.3, 0.5          # how far short of each target the arm stops: deg on turns, mm on slides
UNIT = np.r_[np.full(3, 1e-3), np.full(3, math.radians(1.0))]
BELT_POINTS = 200                        # under the belt look's 528, so the thinning runs


class StictionDriver(T.ToyDriver):
    """The toy arm stopping short of every commanded stop (from the side it came), the camera seeing it where it is."""

    def __init__(self, seed=11):
        super().__init__()
        self.short = np.random.default_rng(seed)
        self.commanded, self.measured = {}, {}

    def run(self, plan):
        self.calls.append(("run", plan.name))
        target = previous = q = None
        captures = {}
        for step in plan.steps:
            message = step.message
            if isinstance(message, JointCommandSequence):
                command = next(s for s in message.steps if isinstance(s, Command))
                positions = {c.joint: c.position for c in command.commands}
                previous, target = target, np.array([positions[j] for j in T.JOINTS])
                came_from = np.sign(target - (target if previous is None else previous))
                came_from[came_from == 0] = 1.0
                q = target - came_from * self.short.uniform(SHORT_MIN, SHORT_MAX, 6) * UNIT
                self.t += 2.0
            elif isinstance(message, Capture):
                self.t += 0.1
                self.commanded[message.tag], self.measured[message.tag] = target.copy(), q.copy()
                state = JointState(name=T.JOINTS, position=q, header=Header(stamp=self.t))
                if message.tag == "belt":
                    frame = PointCloud(points=T._belt_look(), header=Header(stamp=self.t, frame_id="overhead_optical"))
                else:
                    corners = T._corners(q) + self.rng.normal(0.0, 0.2, (4, 2))
                    frame = FiducialArray(header=Header(stamp=self.t, frame_id="overhead_optical"), detections=(
                        FiducialDetection(id=20, dictionary="DICT_4X4_50", corners=corners),))
                captures[message.tag] = CaptureRecord(frame, state, self.t, 0.0)
        return Recording(captures)


class ReplayDriver(T.ToyDriver):
    """A driver that plays back a recording already made: the BT leaf, fed the exact bytes a refit reads."""

    def __init__(self, recording):
        super().__init__()
        self.recording = recording

    def run(self, plan):
        self.calls.append(("run", plan.name))
        return self.recording


@pytest.fixture(scope="module")
def made():
    plan = T._plan()
    driver = StictionDriver()
    rd = driver.robot_copy.description
    recording = driver.run(hand_eye_stop_sequence(rd, plan, "overhead", park=rd.hand_eye_park))
    return plan, rd, recording, driver


def _belt_error_mm(camera) -> float:
    """Where the fitted camera puts belt points it sees through the true one: the worst miss, mm."""
    xs, ys = np.meshgrid(np.linspace(-0.49, -0.19, 7), np.linspace(-0.07, 0.06, 4))
    belt = np.column_stack([xs.ravel(), ys.ravel(), np.full(xs.size, 0.02)])
    relocate = np.asarray(camera, float) @ np.linalg.inv(T.TRUE_CAMERA)
    return 1e3 * float(np.linalg.norm(belt @ relocate[:3, :3].T + relocate[:3, 3] - belt, axis=1).max())


def _fit(views):
    return fit_hand_eye(views, intrinsics=T.INTRINSICS, mount=T.MOUNT, camera_prior=T.CAMERA_NOMINAL)


def _leaf(recording, plan, max_belt_points=BELT_POINTS):
    board = {}
    result = collect_hand_eye.tick(board, {"robot": ReplayDriver(recording), "plan": plan.to_dict(),
                                           "camera": "overhead", "marker_id": 20,
                                           "max_belt_points": max_belt_points, "now_s": T.NOW_S})
    assert result[0] == "SUCCESS", board.get("last_error")
    return result[1]


def _bytes(value) -> str:
    return json.dumps(value, sort_keys=True)


def test_the_recording_really_has_the_arm_short_of_every_target(made):
    plan, _, _, driver = made
    for stop in plan.stops:
        gap = np.abs(driver.commanded[stop.name] - driver.measured[stop.name]) / UNIT
        assert np.all(gap >= SHORT_MIN - 1e-9) and np.all(gap <= SHORT_MAX + 1e-9), stop.name


def test_views_carry_the_measured_joints_and_the_tool_pose_at_them_never_the_planned(made):
    plan, rd, recording, driver = made
    observations = hand_eye_fit.observations_from_recording(rd, recording, plan=plan, max_belt_points=BELT_POINTS)
    assert [view.name for view in observations.views] == [stop.name for stop in plan.stops]
    for view in observations.views:
        measured, commanded = driver.measured[view.name], driver.commanded[view.name]
        assert [view.joints[j] for j in T.JOINTS] == pytest.approx(measured, abs=1e-12)
        np.testing.assert_allclose(view.tool_pose, T.tool_frames(measured)[0], atol=1e-12)
        assert np.abs(np.asarray(view.tool_pose) - T.tool_frames(commanded)[0]).max() > 1e-4
        # the plan is kept beside the views, as what was asked for, so the gap can be reported
        assert [observations.commanded[view.name][j] for j in T.JOINTS] == pytest.approx(commanded, abs=1e-12)
    assert observations.stamp == max(capture.stamp for capture in recording.captures.values())
    belt = np.asarray(recording.captures["belt"].frame.points, float)
    assert 0 < len(observations.belt_points_camera_m) <= BELT_POINTS < len(belt)
    np.testing.assert_array_equal(observations.belt_points_camera_m, thin_points(belt, BELT_POINTS))


def test_the_bt_leaf_and_an_offline_replay_produce_identical_observations(made):
    plan, rd, recording, _ = made
    replay = hand_eye_fit.observations_from_recording(rd, recording, plan=plan, max_belt_points=BELT_POINTS)
    leaf = _leaf(recording, plan)
    assert _bytes(leaf) == _bytes(replay.to_dict())
    assert [HandEyeView.from_dict(view).joints for view in leaf["views"]] == [view.joints for view in replay.views]


def test_the_leaf_output_is_byte_for_byte_what_it_wrote_before(made):
    """The pin on the refactor: the leaf's views and belt look as the inline code built them before the extraction."""
    plan, rd, recording, _ = made
    views, belt = views_from_recording(rd, recording, marker_id=20)
    stamp = max(capture.stamp for capture in recording.captures.values())
    before = {"views": [view.to_dict() for view in views],
              "belt_look": {"points_camera_m": thin_points(belt, BELT_POINTS).tolist(), "stamp": float(stamp)}}
    assert _bytes(_leaf(recording, plan)) == _bytes(before)


def test_a_fit_on_the_measured_joints_finds_the_hidden_camera_and_the_planned_ones_miss_it(made):
    plan, rd, recording, _ = made
    observations = hand_eye_fit.observations_from_recording(rd, recording, plan=plan)
    measured = _fit(list(observations.views))
    planned = _fit([HandEyeView(name=view.name, stamp=view.stamp, corners_px=view.corners_px,
                                tool_pose=T.tool_frames([observations.commanded[view.name][j] for j in T.JOINTS])[0])
                    for view in observations.views])
    on_measured, on_planned = _belt_error_mm(measured.camera), _belt_error_mm(planned.camera)
    assert on_measured < 0.3, on_measured
    assert on_planned > 0.5 and on_planned > 5.0 * on_measured, (on_measured, on_planned)
