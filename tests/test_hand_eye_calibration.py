"""HandEyeCalibration: the subtree, its face-on planner, its fit and its gates (acceptance, written before the code).

Zach, 2026-12-02 (daily note): "we shouldn't have the hand down. The hand should be positioned so that the marker is as
visible as possible to the camera. Try to be straight on ... randomly sample ... a rectangular workspace that you want to
cover at set points with the marker on the hand set at an angle where it can see ... If the conveyor belt stuff has
already been calibrated then it doesn't need to do that any more ... if the calibration is already recent and doesn't
need to be redone that's also fine. I just want a sub tree for hand eye calibration."

The arm here is a toy with injected kinematics (the layer rule: robot_skills never imports an arm package): six joints,
x y z then three turns, the hand marker #20 mounted as on bam_fb_v2 (its face along the tool's -x), a claw along the
tool's +y, a flat belt at z = 0 and an overhead camera 0.62 m up looking down. A hidden true camera and mount make the
camera's pictures; the fit only sees pixels and the model.

The belt comparison is a sibling's `robot_skills.skills.calibrate.felt_vs_seen.compare_felt_seen` (frozen signature);
until it lands, `_felt_vs_seen` below stands in for it in THIS test only.
"""

from __future__ import annotations

import json
import math
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from robot_msgs.control import Capture, CaptureRecord, Command, HwCommandSequence, JointCommandSequence, Recording, check
from robot_msgs.fiducial import FiducialArray, FiducialDetection, FiducialMount, marker_object_points
from robot_msgs.geometry import Pose, PoseStamped
from robot_msgs.manipulation import NamedPose
from robot_msgs.robot import RobotConfig, RobotCopy
from robot_msgs.sensor import CameraInfo, JointState, PointCloud
from robot_msgs.std import Header
from robot_msgs.trajectory import JointLimits

from robot_skills.skills.calibrate.hand_eye_fit import HandEyeFit, HandEyeView, fit_hand_eye
from robot_skills.skills.calibrate.hand_eye_report import (
    HandEyeGates,
    HandEyeReport,
    belt_felt_is_fresh,
    check_hand_eye,
    hand_eye_is_fresh,
)
from robot_skills.skills.calibrate.hand_eye_stops import (
    HandEyeArm,
    HandEyeStopPlan,
    HandEyeWorkspace,
    hand_eye_stop_sequence,
    plan_hand_eye_stops,
    stop_path_floor_m,
)

REPO = Path(__file__).resolve().parents[1] / "src" / "robot_skills"
JOINTS = ("x", "y", "z", "turn_a", "turn_b", "turn_c")
LOWER = (-0.60, -0.20, 0.00, -math.pi, -math.pi, -math.pi)
UPPER = (0.00, 0.20, 0.45, math.pi, math.pi, math.pi)
DAY_S = 24 * 60 * 60
NOW_S = 1_000_000.0
K = np.array([[1366.85, 0.0, 960.27], [0.0, 1367.14, 547.57], [0.0, 0.0, 1.0]])
INTRINSICS = CameraInfo(width=1920, height=1080, k=K, header=Header(frame_id="overhead_optical"))
# the claw: a line of points along the tool's +y to its tip (bam_fb_v2's claw v2.1 tip, 214 mm out from W3)
CLAW = np.array([[0.0, y, 0.0] for y in np.linspace(0.06, 0.21, 7)] + [[0.013, 0.2145, 0.0]])
BELT = ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))  # point, normal up
WORKSPACE = HandEyeWorkspace(
    x_m=(-0.49, -0.19), y_m=(-0.07, 0.06), heights_m=(0.06, 0.12), grid_step_m=0.075, random_stops=6, seed=3,
    belt_point_m=BELT[0], belt_normal_up=BELT[1], claw_floor_m=0.015,
)


def _rot(axis, angle):
    axis = np.asarray(axis, float)
    a = np.asarray(angle, float)[..., None, None]
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * (k @ k)


def tool_frames(q):
    """Base-from-tool for each row of q: translate (x, y, z), then turn about z, y, x."""
    q = np.atleast_2d(np.asarray(q, float))
    out = np.repeat(np.eye(4)[None], len(q), axis=0)
    out[:, :3, :3] = _rot((0, 0, 1), q[:, 3]) @ _rot((0, 1, 0), q[:, 4]) @ _rot((1, 0, 0), q[:, 5])
    out[:, :3, 3] = q[:, :3]
    return out


def floor_points(q):
    tool = tool_frames(q)
    return np.einsum("nij,kj->nki", tool[:, :3, :3], CLAW) + tool[:, None, :3, 3]


def _matrix(xyz, rotvec=(0.0, 0.0, 0.0)):
    out = np.eye(4)
    rotvec = np.asarray(rotvec, float)
    angle = float(np.linalg.norm(rotvec))
    out[:3, :3] = np.eye(3) if angle == 0 else _rot(rotvec / angle, angle)
    out[:3, 3] = xyz
    return out


# #20 as mounted on bam_fb_v2's hard_stop_3: its face along the tool's -x (markers.json, quat wxyz 0.707 0 -0.707 0)
MOUNT_POSE = _matrix((-0.027173676, 0.056598066, 0.0), (0.0, -math.pi / 2, 0.0))
MOUNT = FiducialMount(id=20, dictionary="DICT_4X4_50", marker_length=0.028, pose=Pose.from_matrix(MOUNT_POSE),
                      header=Header(frame_id="tool"))
TRUE_MOUNT = MOUNT_POSE @ _matrix((0.0008, -0.0006, 0.0005), np.radians((0.3, -0.4, 0.2)))
# the overhead camera: optical z down, x along base x
CAMERA_NOMINAL = np.array([[1.0, 0, 0, -0.22], [0, -1.0, 0, 0.03], [0, 0, -1.0, 0.62], [0, 0, 0, 1.0]])
TRUE_CAMERA = CAMERA_NOMINAL @ _matrix((0.006, -0.004, 0.008), np.radians((0.6, -0.5, 0.8)))
SEEDS = ((-0.34, 0.0, 0.10, 0.0, 1.2, 0.0), (-0.30, 0.0, 0.20, 1.5, 1.2, 0.0), (-0.40, 0.0, 0.15, -1.5, 1.2, 0.3))


def toy_arm(upper=UPPER):
    return HandEyeArm(joint_names=JOINTS, lower=LOWER, upper=upper, tool_frames=tool_frames,
                      floor_points=floor_points, seeds=SEEDS)


def _plan(arm=None, workspace=WORKSPACE):
    return plan_hand_eye_stops(arm or toy_arm(), MOUNT, CAMERA_NOMINAL, workspace, intrinsics=INTRINSICS)


@pytest.fixture(scope="module")
def plan():
    return _plan()


def _belt_height(points):
    point, normal = (np.asarray(v, float) for v in BELT)
    return (np.asarray(points, float) - point) @ normal


def _project(camera, points):
    inverse = np.linalg.inv(camera)
    local = points @ inverse[:3, :3].T + inverse[:3, 3]
    return local[:, :2] / local[:, 2:3] * np.diag(K)[:2] + K[:2, 2]


def _corners(q, camera=TRUE_CAMERA, mount=TRUE_MOUNT):
    tool = tool_frames(q)[0]
    points = marker_object_points(MOUNT.marker_length) @ (tool @ mount)[:3, :3].T + (tool @ mount)[:3, 3]
    return _project(camera, points)


def _views(plan, noise_px=0.2, seed=0, bad=None, bad_px=4.0):
    rng = np.random.default_rng(seed)
    views = []
    for index, stop in enumerate(plan.stops):
        q = np.asarray(stop.pose.positions, float)
        corners = _corners(q) + rng.normal(0.0, noise_px, (4, 2))
        if stop.name == bad:
            corners = corners + np.array([bad_px, -bad_px])
        views.append(HandEyeView(name=stop.name, stamp=NOW_S - 100.0 + index, tool_pose=tool_frames(q)[0],
                                 corners_px=corners))
    return views


def _description(limits=None):
    class Description:
        base_frame = "base_link"
        intrinsics = INTRINSICS
        fiducials = (MOUNT,)
        camera_prior = PoseStamped(pose=Pose.from_matrix(CAMERA_NOMINAL), header=Header(stamp=0.0, frame_id="base_link"))
        hand_eye_workspace = WORKSPACE
        hand_eye_park = NamedPose(name="ready", group="arm", joint_names=JOINTS,
                                  positions=(-0.30, 0.0, 0.30, 0.0, 1.2, 0.0))

        def joint_limits(self):
            return limits or JointLimits(joint_names=JOINTS, min_position=LOWER, max_position=UPPER,
                                         max_velocity=(0.5,) * 6, max_effort=(50.0,) * 6)

        def tool_pose(self, joint_state):
            measured = dict(zip(joint_state.name, joint_state.position, strict=True))
            return Pose.from_matrix(tool_frames([measured[j] for j in JOINTS])[0])

        def hand_eye_arm(self):
            return toy_arm()

    return Description()


# ---------------------------------------------------------------------------------------- the stand-in (this file only)


def _felt_vs_seen():
    """compare_felt_seen's frozen signature, the simplest honest version: the seen surface's height at each touch's
    xy (the median of the seen points within radius_m), felt minus seen in mm, within tolerance_mm."""
    from dataclasses import dataclass
    from typing import Any

    @dataclass(frozen=True)
    class FeltPoint:
        name: str
        xyz_base_m: Any
        stamp: float

    @dataclass(frozen=True)
    class SeenSurface:
        points_base_m: Any
        plane: Any
        camera_pose_stamp: float
        source: str

    def compare_felt_seen(felt, seen, *, tolerance_mm=1.0, radius_m=0.015, grid_xy_m=None):
        cloud = np.asarray(seen.points_base_m, float)
        rows = []
        for point in felt:
            xyz = np.asarray(point.xyz_base_m, float)
            near = cloud[np.linalg.norm(cloud[:, :2] - xyz[:2], axis=1) <= radius_m]
            difference = 1e3 * (xyz[2] - float(np.median(near[:, 2]))) if len(near) else float("nan")
            rows.append({"name": point.name, "felt_minus_seen_mm": difference,
                         "within": bool(abs(difference) <= tolerance_mm)})
        return {"points": rows, "felt_plane": None, "map": {"xy_m": [], "deviation_mm": []},
                "summary": {"points": len(rows), "within": sum(r["within"] for r in rows)}}

    module = types.ModuleType("robot_skills.skills.calibrate.felt_vs_seen")
    module.FeltPoint, module.SeenSurface, module.compare_felt_seen = FeltPoint, SeenSurface, compare_felt_seen
    return module


@pytest.fixture(autouse=True)
def felt_vs_seen(monkeypatch):
    try:
        import robot_skills.skills.calibrate.felt_vs_seen as real  # noqa: F401  (the sibling's, once landed)
    except ImportError:
        monkeypatch.setitem(sys.modules, "robot_skills.skills.calibrate.felt_vs_seen", _felt_vs_seen())


def _touches(stamp, depth_bias_m=0.0):
    """Four touches on the true belt over the pick region, stamped."""
    xy = ((-0.45, -0.05), (-0.23, -0.05), (-0.23, 0.04), (-0.45, 0.04))
    return [{"name": f"t{i}", "xyz_base_m": [x, y, 0.0], "stamp": stamp} for i, (x, y) in enumerate(xy)]


def _belt_look(depth_bias_m=0.0):
    """The camera's belt points, in its optical frame, through the TRUE camera; a depth bias moves each along its ray."""
    xs, ys = np.meshgrid(np.linspace(-0.50, -0.18, 33), np.linspace(-0.08, 0.07, 16))
    points = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)])
    inverse = np.linalg.inv(TRUE_CAMERA)
    local = points @ inverse[:3, :3].T + inverse[:3, 3]
    return local * (1.0 + depth_bias_m / np.linalg.norm(local, axis=1))[:, None]


# ---------------------------------------------------------------------------------------- the face-on planner


def test_plan_faces_the_marker_to_the_camera_and_covers_the_grid(plan):
    assert isinstance(plan, HandEyeStopPlan)
    grid = [stop for stop in plan.stops if stop.kind == "grid"]
    random = [stop for stop in plan.stops if stop.kind == "random"]
    assert len(grid) == 5 * 3 * 2 and not plan.unreached, [u.why for u in plan.unreached]
    assert len(random) == WORKSPACE.random_stops
    lower, upper = np.asarray(LOWER), np.asarray(UPPER)
    camera = CAMERA_NOMINAL[:3, 3]
    for stop in plan.stops:
        q = np.asarray(stop.pose.positions, float)
        assert stop.pose.joint_names == JOINTS
        assert np.all(q >= lower - 1e-9) and np.all(q <= upper + 1e-9), stop.name
        marker = tool_frames(q)[0] @ MOUNT_POSE
        to_camera = camera - marker[:3, 3]
        facing = math.degrees(math.acos(min(1.0, marker[:3, 2] @ to_camera / np.linalg.norm(to_camera))))
        assert abs(facing - stop.facing_deg) < 0.05, stop.name           # the plan reports what the model gives
        assert stop.floor_mm >= 15.0 - 1e-6 and float(_belt_height(floor_points(q)[0]).min()) >= 0.015 - 1e-6
        if stop.kind == "grid":
            assert stop.facing_deg <= 5.0, (stop.name, stop.facing_deg)    # straight on, as near as the arm allows
            assert stop.miss_mm <= 2.0, (stop.name, stop.miss_mm)          # the marker is where the grid asked
        else:
            assert stop.facing_deg <= WORKSPACE.max_facing_deg
        u, v = _project(CAMERA_NOMINAL, marker[:3, 3][None])[0]
        assert 20 <= u <= 1900 and 20 <= v <= 1060, stop.name
    heights = sorted({round(stop.target_m[2], 4) for stop in grid})
    assert heights == [0.06, 0.12]
    assert plan.to_dict() == _plan().to_dict(), "a seed makes the same plan"
    assert HandEyeStopPlan.from_dict(json.loads(json.dumps(plan.to_dict()))).to_dict() == plan.to_dict()


def test_grid_points_the_arm_cannot_reach_face_on_are_reported_with_the_best_facing():
    plan = _plan(toy_arm(upper=(0.00, 0.20, 0.05, math.pi, math.pi, math.pi)))  # the hand never above 50 mm
    high = [u for u in plan.unreached if u.kind == "grid"]
    assert len(high) == 15 and all(abs(u.target_m[2] - 0.12) < 1e-9 for u in high)
    for missed in high:
        assert missed.why
        assert missed.best_facing_deg is None or missed.best_facing_deg > 0.0
    assert all(stop.kind != "grid" or abs(stop.target_m[2] - 0.06) < 1e-9 for stop in plan.stops)
    assert plan.coverage()["grid_reached"] == 15 and plan.coverage()["grid_asked"] == 30


def test_the_plan_flies_as_settled_moves_each_followed_by_a_capture_then_a_belt_look(plan):
    description = _description()
    sequence = hand_eye_stop_sequence(description, plan, "overhead", park=description.hand_eye_park)
    assert isinstance(sequence, HwCommandSequence)
    assert sequence.devices == {"arm": "joints", "overhead": "camera"}
    assert check(sequence, description) == []
    tags = [step.message.tag for step in sequence.steps if isinstance(step.message, Capture)]
    assert tags == [stop.name for stop in plan.stops] + ["belt"]


def test_moving_between_stops_keeps_the_claw_over_the_belt(plan):
    description = _description()
    park = np.asarray(description.hand_eye_park.positions, float)
    assert stop_path_floor_m(toy_arm(), plan, park, WORKSPACE, speed=0.45) >= WORKSPACE.claw_floor_m - 1e-3


# ---------------------------------------------------------------------------------------- the fit


def test_fit_on_all_stops_recovers_the_camera_and_reports_each_stop_left_out(plan):
    views = _views(plan)
    fit = fit_hand_eye(views, intrinsics=INTRINSICS, mount=MOUNT, camera_prior=CAMERA_NOMINAL)
    assert isinstance(fit, HandEyeFit) and fit.converged
    error = np.linalg.inv(TRUE_CAMERA) @ fit.camera
    assert np.linalg.norm(error[:3, 3]) < 3e-3
    assert math.degrees(math.acos(min(1.0, (np.trace(error[:3, :3]) - 1) / 2))) < 0.2
    # what matters: where the fitted camera puts a point on the belt it sees through the true one, under 1 mm
    xs, ys = np.meshgrid(np.linspace(-0.49, -0.19, 7), np.linspace(-0.07, 0.06, 4))
    belt = np.column_stack([xs.ravel(), ys.ravel(), np.full(xs.size, 0.02)])
    relocate = fit.camera @ np.linalg.inv(TRUE_CAMERA)
    moved = belt @ relocate[:3, :3].T + relocate[:3, 3]
    assert float(np.linalg.norm(moved - belt, axis=1).max()) < 1e-3
    assert fit.stops_used == len(plan.stops)                       # every stop is in the installed fit
    assert [row["name"] for row in fit.rows] == [view.name for view in views]
    f = 0.5 * (K[0, 0] + K[1, 1])
    for row in fit.rows:
        assert row["seen"]
        assert row["fit_mm"] == pytest.approx(row["fit_px"] * row["depth_m"] / f * 1e3, rel=1e-6)
        assert row["left_out_mm"] == pytest.approx(row["left_out_px"] * row["depth_m"] / f * 1e3, rel=1e-6)
        assert row["left_out_px"] < 1.0
    assert HandEyeFit.from_dict(json.loads(json.dumps(fit.to_dict()))).to_dict() == fit.to_dict()


def test_a_stop_the_model_disagrees_with_stands_out_when_left_out(plan):
    bad = plan.stops[7].name
    fit = fit_hand_eye(_views(plan, bad=bad), intrinsics=INTRINSICS, mount=MOUNT, camera_prior=CAMERA_NOMINAL)
    left_out = {row["name"]: row["left_out_mm"] for row in fit.rows}
    assert max(left_out, key=left_out.get) == bad
    assert left_out[bad] > 3.0 * float(np.median(list(left_out.values())))


def test_a_stop_where_the_marker_was_not_seen_is_kept_as_a_row_but_not_fitted(plan):
    views = _views(plan)
    views[2] = HandEyeView(name=views[2].name, stamp=views[2].stamp, tool_pose=views[2].tool_pose, corners_px=None)
    fit = fit_hand_eye(views, intrinsics=INTRINSICS, mount=MOUNT, camera_prior=CAMERA_NOMINAL)
    assert fit.stops_used == len(views) - 1
    row = fit.rows[2]
    assert row["seen"] is False and row["left_out_mm"] is None


# ---------------------------------------------------------------------------------------- the check and its gates


def _check(plan, depth_bias_m=0.0, touches=None, gates=HandEyeGates()):
    fit = fit_hand_eye(_views(plan), intrinsics=INTRINSICS, mount=MOUNT, camera_prior=CAMERA_NOMINAL)
    touches = _touches(NOW_S - 600.0) if touches is None else touches
    return check_hand_eye(fit, plan, touches, _belt_look(depth_bias_m), gates=gates, now_s=NOW_S)


def test_the_check_passes_a_good_calibration_and_says_why(plan):
    report = _check(plan)
    assert isinstance(report, HandEyeReport)
    assert report.passed, report.reasons
    assert set(report.gates) >= {"stops_seen", "left_out_p95_mm", "belt_touches", "belt_felt_minus_seen_mm"}
    assert all(gate["passed"] for gate in report.gates.values())
    assert len(report.stops) == len(plan.stops)
    row = report.stops[0]
    for key in ("name", "kind", "target_m", "facing_deg", "fit_px", "fit_mm", "left_out_px", "left_out_mm"):
        assert key in row
    assert len(report.belt["points"]) == 4
    assert all(abs(p["felt_minus_seen_mm"]) <= 1.0 for p in report.belt["points"])
    json.dumps(report.to_dict())


def test_the_belt_gate_catches_a_camera_that_sees_the_belt_2mm_off(plan):
    report = _check(plan, depth_bias_m=0.002)
    assert not report.passed
    assert not report.gates["belt_felt_minus_seen_mm"]["passed"]
    assert report.gates["left_out_p95_mm"]["passed"], "the reprojection cannot see depth: only the belt does"
    assert any("belt" in reason for reason in report.reasons)


def test_too_few_touches_fail_closed(plan):
    report = _check(plan, touches=_touches(NOW_S - 600.0)[:2])
    assert not report.passed and not report.gates["belt_touches"]["passed"]


# ---------------------------------------------------------------------------------------- freshness


def _pose_dict(stamp):
    return PoseStamped(pose=Pose.from_matrix(TRUE_CAMERA), header=Header(stamp=stamp, frame_id="base_link")).to_dict()


def test_hand_eye_is_fresh_only_when_young_and_its_own_check_passed():
    pose = _pose_dict(NOW_S - 3600.0)
    passed = {"passed": True, "camera_pose_stamp": NOW_S - 3600.0, "stamp": NOW_S - 3500.0}
    assert hand_eye_is_fresh(pose, passed, now_s=NOW_S, max_age_s=DAY_S)
    assert not hand_eye_is_fresh(_pose_dict(NOW_S - DAY_S - 1.0), {**passed, "camera_pose_stamp": NOW_S - DAY_S - 1.0},
                                 now_s=NOW_S, max_age_s=DAY_S)
    assert not hand_eye_is_fresh(pose, {**passed, "passed": False}, now_s=NOW_S, max_age_s=DAY_S)
    assert not hand_eye_is_fresh(pose, {**passed, "camera_pose_stamp": NOW_S - 9000.0}, now_s=NOW_S, max_age_s=DAY_S)
    assert not hand_eye_is_fresh(pose, None, now_s=NOW_S, max_age_s=DAY_S)
    assert not hand_eye_is_fresh(None, passed, now_s=NOW_S, max_age_s=DAY_S)


def test_belt_felt_is_fresh_needs_three_spread_touches_since_the_homing():
    touches = {"points": _touches(NOW_S - 600.0)}
    assert belt_felt_is_fresh(touches, homed_at_s=NOW_S - 7200.0, now_s=NOW_S, max_age_s=DAY_S)
    assert not belt_felt_is_fresh(touches, homed_at_s=NOW_S - 60.0, now_s=NOW_S, max_age_s=DAY_S)   # homed since
    assert not belt_felt_is_fresh(touches, homed_at_s=None, now_s=NOW_S, max_age_s=DAY_S)            # cannot tell
    assert not belt_felt_is_fresh({"points": _touches(NOW_S - DAY_S - 5.0)}, homed_at_s=0.0, now_s=NOW_S,
                                  max_age_s=DAY_S)
    in_a_line = [{"name": f"t{i}", "xyz_base_m": [-0.45 + 0.1 * i, 0.0, 0.0], "stamp": NOW_S - 600.0} for i in range(4)]
    assert not belt_felt_is_fresh({"points": in_a_line}, homed_at_s=0.0, now_s=NOW_S, max_age_s=DAY_S)
    assert not belt_felt_is_fresh({"points": _touches(NOW_S - 600.0)[:2]}, homed_at_s=0.0, now_s=NOW_S,
                                  max_age_s=DAY_S)


# ---------------------------------------------------------------------------------------- the subtree, ticked


class ToyDriver:
    """The toy arm and camera behind robot_bt's sequence-driver interface: run(plan) plays a HwCommandSequence (each
    move lands exactly on its command, each capture renders #20 through the hidden true camera), touch_off(spec) feels
    the true belt under each touch."""

    def __init__(self, depth_bias_m=0.0):
        self.robot_copy = RobotCopy(_description(), RobotConfig(name="toy arm"), None)
        self.depth_bias_m = depth_bias_m
        self.t = NOW_S
        self.calls = []
        self.saved = []
        self.rng = np.random.default_rng(5)

    def clock_s(self):
        return self.t

    def run(self, plan):
        self.calls.append(("run", plan.name))
        q = None
        captures = {}
        for step in plan.steps:
            message = step.message
            if isinstance(message, JointCommandSequence):
                command = next(s for s in message.steps if isinstance(s, Command))
                positions = {c.joint: c.position for c in command.commands}
                q = np.array([positions[j] for j in JOINTS])
                self.t += 2.0
            elif isinstance(message, Capture):
                self.t += 0.1
                state = JointState(name=JOINTS, position=q, header=Header(stamp=self.t))
                if message.tag == "belt":
                    frame = PointCloud(points=_belt_look(self.depth_bias_m), header=Header(stamp=self.t,
                                                                                           frame_id="overhead_optical"))
                else:
                    corners = _corners(q) + self.rng.normal(0.0, 0.2, (4, 2))
                    frame = FiducialArray(header=Header(stamp=self.t, frame_id="overhead_optical"), detections=(
                        FiducialDetection(id=20, dictionary="DICT_4X4_50", corners=corners),))
                captures[message.tag] = CaptureRecord(frame, state, self.t, 0.0)
        return Recording(captures)

    def touch_off(self, spec):
        self.calls.append(("touch_off", len(spec.touches)))
        self.t += 60.0
        return [{"name": touch.name, "xyz_base_m": [touch.start_xyz_m[0], touch.start_xyz_m[1], 0.0], "stamp": self.t}
                for touch in spec.touches]

    def save_hand_eye(self, report):
        self.saved.append(report)


def _tick(driver, **board):
    from robot_behaviour_tree.repo import Repo
    from robot_behaviour_tree.run import BehaviorTree
    from robot_msgs.behavior import BTState

    tree = BehaviorTree(Repo.load(REPO), "HandEyeCalibration", robot=driver)
    tree.set_state(BTState(tree_id="HandEyeCalibration", blackboard=board, clock_s=driver.t))
    state = tree.run_until_done()
    return tree, {key: value for key, value in state.blackboard.items()}


def _fresh_belt():
    return {"belt_touches": {"points": _touches(NOW_S - 600.0)}, "homed_at_s": NOW_S - 7200.0}


def test_a_recent_passed_calibration_skips_everything():
    driver = ToyDriver()
    pose = _pose_dict(NOW_S - 3600.0)
    check_entry = {"passed": True, "camera_pose_stamp": NOW_S - 3600.0, "stamp": NOW_S - 3500.0}
    tree, board = _tick(driver, camera_pose=pose, camera_pose_check=check_entry, **_fresh_belt())
    assert tree.result == "SUCCESS" and tree.ran == ()
    assert driver.calls == [] and board["camera_pose"]["header"]["stamp"] == NOW_S - 3600.0


def test_a_stale_calibration_is_redone_and_promoted_without_touching_a_fresh_belt():
    driver = ToyDriver()
    old = _pose_dict(NOW_S - 31 * DAY_S)
    tree, board = _tick(driver, camera_pose=old, camera_pose_check={"passed": True, "camera_pose_stamp": NOW_S - 31 * DAY_S,
                                                                    "stamp": NOW_S - 31 * DAY_S}, **_fresh_belt())
    assert tree.result == "SUCCESS", board.get("last_error")
    assert [call[0] for call in driver.calls] == ["run"], "the belt was felt within the day, on this homing"
    assert tree.ran == ("PlanHandEyeStops", "CollectHandEye", "FitHandEye", "CheckHandEye", "PromoteHandEye")
    new = PoseStamped.from_dict(board["camera_pose"])
    assert new.header.stamp > NOW_S
    assert np.linalg.norm(new.pose.to_matrix()[:3, 3] - TRUE_CAMERA[:3, 3]) < 2e-3
    assert board["camera_pose_check"]["passed"] and board["camera_pose_check"]["camera_pose_stamp"] == new.header.stamp
    assert board["hand_eye_report"]["passed"] and driver.saved and driver.saved[-1]["passed"]
    # run again: now it is fresh, so nothing moves
    again = ToyDriver()
    again.t = driver.t + 60.0
    tree, _ = _tick(again, **board)
    assert tree.result == "SUCCESS" and again.calls == []


def test_no_belt_touches_on_this_homing_means_touch_first():
    driver = ToyDriver()
    tree, board = _tick(driver, homed_at_s=NOW_S - 7200.0)
    assert tree.result == "SUCCESS", board.get("last_error")
    assert [call[0] for call in driver.calls] == ["touch_off", "run"]
    assert driver.calls[0][1] >= 3
    assert belt_felt_is_fresh(board["belt_touches"], homed_at_s=NOW_S - 7200.0, now_s=driver.t, max_age_s=DAY_S)


def test_a_failed_gate_keeps_the_installed_pose_and_still_writes_the_report():
    driver = ToyDriver(depth_bias_m=0.002)
    installed = _pose_dict(NOW_S - 3600.0)
    tree, board = _tick(driver, camera_pose=installed, **_fresh_belt())   # no passed check: not fresh, so it recalibrates
    assert tree.result == "FAILURE"
    assert board["camera_pose"] == installed, "a candidate that fails a gate is never installed"
    assert not hand_eye_is_fresh(board["camera_pose"], board.get("camera_pose_check"), now_s=driver.t, max_age_s=DAY_S)
    report = board["hand_eye_report"]
    assert report["passed"] is False and any("belt" in reason for reason in report["reasons"])
    assert driver.saved and driver.saved[-1]["passed"] is False


def test_the_subtree_xml_states_its_domain_and_its_shape():
    path = REPO / "skills" / "trees" / "HandEyeCalibration.xml"
    text = path.read_text()
    for word in ("In:", "Out:", "camera_pose", "HandEyeReport", "run.rrd", "face"):
        assert word in text, word
    body = ET.parse(path).getroot().find("BehaviorTree")[0]
    assert body.tag == "Fallback"
    first, rest = body[0], body[1]
    assert first.tag == "IsHandEyeFresh" and rest.tag == "Sequence"
    assert [child.tag for child in rest] == ["Fallback", "PlanHandEyeStops", "CollectHandEye", "FitHandEye",
                                             "CheckHandEye", "PromoteHandEye"]
    assert [child.tag for child in rest[0]] == ["IsBeltFeltFresh", "TouchBelt"]
