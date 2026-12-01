"""Device-free C2 acceptance. Use the interpreter and isolation command in tests/twins.py
with tests/test_hand_eye.py as its pytest target.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

import cv2
import mujoco
import numpy as np
import pytest
from purity import names_in
from robot_controllers.bench.fivebar import (
    FIVEBAR_HOME_Q,
    TOOL_SITE,
    closed_qpos,
    load_model,
)
from robot_models.results import CameraPose
from robot_msgs.control import (
    Capture,
    Condition,
    Elapsed,
    HwCommandSequence,
    JointCommandSequence,
    Recording,
    check,
    run_hw_sequence,
    summarize,
)
from robot_msgs.fiducial import FiducialArray, FiducialMount
from robot_msgs.geometry import Pose
from robot_msgs.manipulation import NamedPose
from robot_msgs.sensor import CameraInfo, JointState
from robot_msgs.std import Header
from robot_msgs.trajectory import JointLimits
from scipy.spatial.transform import Rotation
from sim2real.hardware.camera_twin import CameraWorld
from twins import copy_for, open_twin

CAMERA = "overhead"
BASE_FRAME = "base_link"
POSE_COUNT = 12
HOLDOUT = {"pose_2", "pose_7", "pose_10"}
PIXEL_GATE_PX = 0.5
JOINT_OFFSETS_DEG = (
    (0, 0, 0, 0, 0, 0),
    (-12, 3, 7, 5, -9, 4),
    (13, 8, -4, -8, 11, -7),
    (-6, -5, 12, -5, 4, 12),
    (10, -4, -7, 14, -6, 7),
    (-16, 9, 3, 5, 9, -14),
    (15, 4, 11, -12, 4, 9),
    (-4, -7, -3, 10, -14, 5),
    (7, 10, -6, -13, 12, -8),
    (4, -3, 9, 16, -7, -10),
    (-9, 5, -2, -9, 1, 15),
    (11, 6, 4, 7, -12, 11),
)


@cache
def _nominal_model():
    return load_model(nominal=True)


@dataclass(frozen=True)
class HandEyeDescription:
    """Calibration priors supplied to the skill.

    RobotConfig holds each target as a NamedPose component keyed by pose_0 through
    pose_11, in motion order. A closed-chain description supplies joint limits,
    rectified intrinsics, known tool-relative mounts, and measured-state FK
    returning base-from-tool. The output pose is base-from-camera.
    """

    limits: JointLimits
    intrinsics: CameraInfo
    fiducials: tuple[FiducialMount, ...]
    base_frame: str = BASE_FRAME

    def joint_limits(self) -> JointLimits:
        return self.limits

    def tool_pose(self, state: JointState) -> Pose:
        # WHY close the loop from encoder measurements in a separate nominal
        # model. The executing plant owns the true tool pose and stays private.
        measured = dict(zip(state.name, state.position, strict=True))
        angles = [measured[joint] for joint in self.limits.joint_names]
        model = _nominal_model()
        data = mujoco.MjData(model)
        data.qpos[:] = closed_qpos(angles)
        mujoco.mj_kinematics(model, data)
        tool = data.site(TOOL_SITE)
        transform = np.eye(4)
        transform[:3, :3] = tool.xmat.reshape(3, 3)
        transform[:3, 3] = tool.xpos
        return Pose.from_matrix(transform)


def _description_and_config():
    description, config = copy_for("fivebar")
    axes = config.joints.names
    intrinsics = CameraInfo(
        width=1280,
        height=960,
        k=[[730.0, 0, 634.0], [0, 748.0, 486.0], [0, 0, 1]],
        header=Header(frame_id="overhead_optical"),
    )
    tool = Header(frame_id="tool")
    fiducials = (
        FiducialMount(
            id=20, dictionary="DICT_4X4_50", marker_length=0.044, header=tool,
            pose=Pose.from_xyz_rpy(-0.035, 0, 0.031, 0.18, 0.12, 0),
        ),
        FiducialMount(
            id=24, dictionary="DICT_4X4_50", marker_length=0.032, header=tool,
            pose=Pose.from_xyz_rpy(0.035, 0.014, 0.006, 0.4, -0.24, 0.23),
        ),
    )
    nominal = HandEyeDescription(description.joint_limits().select(axes), intrinsics, fiducials)
    positions = np.asarray(FIVEBAR_HOME_Q) + np.deg2rad(JOINT_OFFSETS_DEG)
    poses = {
        f"pose_{index}": NamedPose(name=f"pose_{index}", group="hand_eye", joint_names=axes, positions=position)
        for index, position in enumerate(positions)
    }
    return nominal, config.with_components(poses)


def acceptance_plan():
    """Build the lane's plan from public inputs in a clean process."""
    from robot_skills.skills.calibrate.hand_eye import hand_eye_sequence

    description, config = _description_and_config()
    return hand_eye_sequence(description, config, CAMERA), description


def test_plan_is_statically_admissible_and_unsettled_capture_is_refused():
    import robot_skills.skills.calibrate.hand_eye as hand_eye

    assert names_in(Path(hand_eye.__file__).read_text()) == ([], [])
    plan, description = acceptance_plan()
    assert isinstance(plan, HwCommandSequence)
    assert plan.devices == {"arm": "joints", CAMERA: "camera"}
    assert check(plan, description) == [], summarize(plan)
    assert len(plan.steps) == POSE_COUNT * 2
    for index in range(POSE_COUNT):
        move, capture = plan.steps[index * 2 : index * 2 + 2]
        assert move.address == "arm" and isinstance(move.message, JointCommandSequence)
        assert capture.address == CAMERA and capture.message == Capture(f"pose_{index}")

    move = plan.steps[0]
    sequence = move.message
    final = sequence.primitives[-1]
    assert isinstance(final, Condition)
    unsettled = sequence.replace(
        steps=(*sequence.primitives[:-1], final.replace(until=(Elapsed(duration=0.001),)))
    )
    mutant = plan.replace(steps=(move.replace(message=unsettled), *plan.steps[1:]))
    assert [kind for kind, _ in check(mutant, description)] == ["capture_settle"]
    rejected = run_hw_sequence({}, mutant)
    assert rejected.status == "aborted" and "settle" in rejected.reason


def _capture(plan, description, hidden_pose, seed):
    with open_twin("fivebar") as arm:
        world = CameraWorld(
            camera_pose=hidden_pose,
            intrinsics=description.intrinsics,
            markers=description.fiducials,
            tool_pose=arm.backend.tool_pose,
            clock_s=lambda: arm.read().header.stamp,
            pixel_noise_px=0.12,
            seed=seed,
        )
        with open_twin("camera", world) as camera:
            return run_hw_sequence({"arm": arm, CAMERA: camera}, plan)


def _verify_recording(recording, description):
    assert recording.status == "done", recording.reason
    assert len(recording.runs) == POSE_COUNT
    assert tuple(recording.captures) == tuple(f"pose_{index}" for index in range(POSE_COUNT))
    previous_stamp = 0.0
    tool_positions = []
    for tag, capture in recording.captures.items():
        assert isinstance(capture.frame, FiducialArray), tag
        assert {(item.dictionary, item.id) for item in capture.frame.detections} == {
            (item.dictionary, item.id) for item in description.fiducials
        }, tag
        state = capture.joint_state
        assert isinstance(state, JointState), tag
        assert set(state.name) == set(description.limits.joint_names), tag
        assert capture.stamp > previous_stamp, tag
        assert capture.stamp == capture.frame.header.stamp == state.header.stamp, tag
        assert capture.settle_residual == pytest.approx(np.max(np.abs(state.velocity))), tag
        tool_positions.append(description.tool_pose(state).position.as_array())
        previous_stamp = capture.stamp
    assert np.max(np.ptp(tool_positions, axis=0)) > 0.15, "captured views must span the workspace"


def _held_out_pixel_rms(description, pose, captures):
    """OpenCV projects measured FK and surveyed mounts at unseen stops."""
    camera_from_base = np.linalg.inv(pose.to_matrix())
    rotation_vector, _ = cv2.Rodrigues(camera_from_base[:3, :3])
    mounts = {(mount.dictionary, mount.id): mount for mount in description.fiducials}
    errors = []
    for capture in captures:
        base_from_tool = description.tool_pose(capture.joint_state).to_matrix()
        for detection in capture.frame.detections:
            mount = mounts[detection.dictionary, detection.id]
            half = mount.marker_length / 2
            corners = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]])
            base_from_marker = base_from_tool @ mount.pose.to_matrix()
            points = corners @ base_from_marker[:3, :3].T + base_from_marker[:3, 3]
            pixels, _ = cv2.projectPoints(
                points, rotation_vector, camera_from_base[:3, 3], description.intrinsics.k, None
            )
            errors.extend(pixels.reshape(-1, 2) - detection.corners)
    return float(np.sqrt(np.mean(np.sum(np.square(errors), axis=1))))


@pytest.mark.parametrize(
    ("hidden_xyz", "hidden_rpy_deg", "seed"),
    [
        ((-0.46, -0.12, 0.25), (174, 5, -8), 371),
        ((-0.35, -0.04, 0.34), (186, -4, 12), 563),
    ],
    ids=("camera_a", "camera_b"),
)
def test_identical_plan_recovers_two_hidden_camera_poses(hidden_xyz, hidden_rpy_deg, seed):
    from robot_skills.skills.calibrate.hand_eye import identify_hand_eye

    plan, description = acceptance_plan()
    hidden_pose = Pose.from_xyz_rpy(*hidden_xyz, *np.deg2rad(hidden_rpy_deg))
    recording = _capture(plan, description, hidden_pose, seed)
    _verify_recording(recording, description)
    # WHY drop runs. Their ServoState holds simulator-only truth. The fit sees
    # only the frame and encoder feedback a real capture would contain.
    fitting = Recording(captures={tag: row for tag, row in recording.captures.items() if tag not in HOLDOUT})
    held_out = [row for tag, row in recording.captures.items() if tag in HOLDOUT]
    assert len(held_out) == 3
    estimate = identify_hand_eye(description, fitting)
    assert isinstance(estimate, CameraPose) and estimate.ok, estimate
    assert estimate.pose is not None
    assert estimate.pose.header.frame_id == BASE_FRAME

    actual = hidden_pose.to_matrix()
    fitted = estimate.pose.pose.to_matrix()
    position_mm = 1000 * np.linalg.norm(actual[:3, 3] - fitted[:3, 3])
    rotation_deg = np.rad2deg(Rotation.from_matrix(actual[:3, :3].T @ fitted[:3, :3]).magnitude())
    held_out_px = _held_out_pixel_rms(description, estimate.pose.pose, held_out)
    print(
        f"C2 seed {seed}: position {position_mm:.4f} mm, rotation {rotation_deg:.5f} deg, "
        f"independent held-out {held_out_px:.4f} px, reported held-out {estimate.held_out_rms_px} px"
    )
    assert position_mm <= 1.0
    assert rotation_deg <= 0.2
    assert held_out_px <= PIXEL_GATE_PX
    assert estimate.held_out_rms_px is not None
    assert 0 <= estimate.held_out_rms_px <= PIXEL_GATE_PX
