"""Device-free H6 acceptance on the stock five-bar and projected camera twins.

Run the isolation command in tests/twins.py with tests/test_sign_check.py.
The surveyed pose gives the physical joint angle at board-coordinate zero.
Both worlds share that pose, gravity and camera. Only the wire sign changes.
The identifier gets ordinary encoder, effort and image measurements.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cache
import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from purity import names_in
from robot_controllers.bench.fivebar import (
    FIVEBAR_HOME_Q,
    FIVEBAR_JOINTS,
    TOOL_SITE,
    FivebarFeedforward,
    closed_qpos,
    load_model,
)
from robot_models.results import SignVerdict
from robot_msgs.control import (
    Capture,
    Condition,
    Elapsed,
    HardwareInterface,
    HwCommandSequence,
    JointCommandSequence,
    Settled,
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
from sim2real.hardware import FivebarTwinConfig, FivebarWorld
from sim2real.hardware.camera_twin import CameraWorld
from twins import copy_for, open_twin

CAMERA = "overhead"
JOINT = "revolute_3"
REFERENCE_RAD = math.radians(-25)
NUDGE_RAD = math.radians(2)


@cache
def _nominal_model():
    return load_model(nominal=True)


@cache
def _gravity():
    return FivebarFeedforward("gravity")


@dataclass(frozen=True)
class SignCheckDescription:
    """Public priors. The angle anchor and nominal support torque are in the physical frame."""

    limits: JointLimits
    intrinsics: CameraInfo
    camera_pose: Pose
    fiducials: tuple[FiducialMount, ...]
    sign_joint: str
    sign_reference_pose: NamedPose

    def joint_limits(self) -> JointLimits:
        return self.limits

    def tool_pose(self, state: JointState) -> Pose:
        """Close the five-bar in the nominal model from physical joint angles."""
        model = _nominal_model()
        data = mujoco.MjData(model)
        data.qpos[:] = closed_qpos([state.position_of(joint) for joint in self.limits.joint_names])
        mujoco.mj_kinematics(model, data)
        tool = data.site(TOOL_SITE)
        matrix = np.eye(4)
        matrix[:3, :3] = tool.xmat.reshape(3, 3)
        matrix[:3, 3] = tool.xpos
        return Pose.from_matrix(matrix)

    def gravity_effort(self, state: JointState) -> dict[str, float]:
        """Nominal torque to support the physical pose, in N·m."""
        joints = self.limits.joint_names
        angles = [state.position_of(joint) for joint in joints]
        zeros = np.zeros(len(joints))
        return dict(zip(joints, _gravity()(angles, zeros, zeros), strict=True))


def _description_and_config():
    stock, config = copy_for("fivebar")
    joints = config.joints.names
    axis = joints.index(JOINT)
    physical = np.array(FIVEBAR_HOME_Q)
    physical[axis] = REFERENCE_RAD
    board = physical.copy()
    board[axis] = 0.0
    nudge = board.copy()
    nudge[axis] = NUDGE_RAD
    survey = NamedPose(name="sign_reference_pose", group="sign_check", joint_names=joints, positions=physical)
    nominal = SignCheckDescription(
        limits=stock.joint_limits().select(joints),
        intrinsics=CameraInfo(
            width=1280, height=960, k=[[800, 0, 634], [0, 800, 486], [0, 0, 1]],
            header=Header(frame_id="overhead_optical"),
        ),
        camera_pose=Pose.from_xyz_rpy(-0.44, -0.10, 0.31, *np.deg2rad((174, 5, -8))),
        fiducials=(FiducialMount(
            id=20, dictionary="DICT_4X4_50", marker_length=0.044, header=Header(frame_id="tool"),
            pose=Pose.from_xyz_rpy(-0.035, 0, 0.031, 0.18, 0.12, 0),
        ),),
        sign_joint=JOINT,
        sign_reference_pose=survey,
    )
    return nominal, config.with_components({
        "sign_settle_pose": NamedPose(name="sign_settle_pose", group="sign_check", joint_names=joints, positions=board),
        "sign_probe_pose": NamedPose(name="sign_probe_pose", group="sign_check", joint_names=joints, positions=nudge),
    })


def acceptance_plan():
    """Build one public plan for both private wire signs."""
    from robot_skills.skills.home.sign_check import sign_check_sequence

    rd, config = _description_and_config()
    return sign_check_sequence(rd, config, JOINT, CAMERA), rd


def test_plan_is_pure_and_has_exactly_two_settled_captures():
    import robot_skills.skills.home.sign_check as sign_check

    plan, rd = acceptance_plan()
    assert names_in(Path(sign_check.__file__).read_text()) == ([], [])
    assert isinstance(plan, HwCommandSequence)
    assert plan.to_dict() == acceptance_plan()[0].to_dict()
    assert sorted(plan.devices.values()) == ["camera", "joints"]
    assert plan.devices[CAMERA] == "camera"
    assert check(plan, rd) == [], summarize(plan)
    assert len(plan.steps) == 4
    for arm_step, camera_step, tag in zip(plan.steps[::2], plan.steps[1::2], ("before", "after"), strict=True):
        assert plan.devices[arm_step.address] == "joints"
        assert isinstance(arm_step.message, JointCommandSequence)
        assert arm_step.message.joints and JOINT in arm_step.message.joints
        assert camera_step.address == CAMERA and camera_step.message == Capture(tag)
        final = arm_step.message.primitives[-1]
        assert isinstance(final, Condition)
        assert any(isinstance(predicate, Settled) and JOINT in predicate.joints for predicate in final.until)

    arm_step = plan.steps[2]
    seq = arm_step.message
    no_settle = seq.replace(steps=(*seq.primitives[:-1], Condition((Elapsed(duration=0.05),))))
    mutant = plan.replace(steps=(*plan.steps[:2], arm_step.replace(message=no_settle), plan.steps[3]))
    assert [kind for kind, _ in check(mutant, rd)] == ["capture_settle"]
    refusal = run_hw_sequence({}, mutant)
    assert refusal.status == "aborted" and "settle" in refusal.reason and not refusal.captures


def _capture(plan, rd, sign):
    stock, config = copy_for("fivebar")
    joints = config.joints
    # The plant's wire map hides the actual sign. The interface and the skill keep
    # the unchanged nominal map, so the runner really receives board-frame evidence.
    actual_map = joints.replace(joints={**joints.joints, JOINT: joints.joints[JOINT].replace(sign=sign)})
    private_copy = config.with_components({"joints": actual_map})
    world = FivebarWorld(
        start_q=dict(zip(FIVEBAR_JOINTS, rd.sign_reference_pose.positions, strict=True)),
        encoder_offset={"j1": -REFERENCE_RAD},
    )
    backend = FivebarTwinConfig(world).build(stock, private_copy)
    with HardwareInterface(joints, backend=backend) as arm:
        camera_world = CameraWorld(
            rd.camera_pose, rd.intrinsics, rd.fiducials, tool_pose=backend.tool_pose,
            clock_s=lambda: arm.read().header.stamp, pixel_noise_px=0.04, seed=617,
        )
        with open_twin("camera", camera_world) as camera:
            arm_address = next(address for address, kind in plan.devices.items() if kind == "joints")
            raw = run_hw_sequence({arm_address: arm, CAMERA: camera}, plan)
    assert raw.status == "done", raw.reason
    assert tuple(raw.captures) == ("before", "after")
    assert len(raw.runs) == 2
    for record in raw.captures.values():
        assert isinstance(record.frame, FiducialArray)
        assert record.joint_state is not None
        assert record.stamp == record.joint_state.header.stamp
        assert record.settle_residual is not None and math.isfinite(record.settle_residual)
        assert [(tag.dictionary, tag.id) for tag in record.frame.detections] == [
            (mount.dictionary, mount.id) for mount in rd.fiducials
        ]
    assert raw.captures["after"].stamp > raw.captures["before"].stamp
    before, after = [run.states[-1] for run in raw.runs]
    axis_before = before.name.index(JOINT)
    axis_after = after.name.index(JOINT)
    physical_delta = after.truth.position[axis_after] - before.truth.position[axis_before]
    board_delta = after.position[axis_after] - before.position[axis_before]
    frame_error_deg = math.degrees(physical_delta - sign * board_delta)
    assert abs(frame_error_deg) <= 0.02
    assert abs(math.degrees(physical_delta)) > 0.6
    print(f"hidden sign {sign:+d}: board nudge {math.degrees(board_delta):+.6f}°, "
          f"physical {math.degrees(physical_delta):+.6f}°, sign-map error {frame_error_deg:+.6f}°")
    # Simulator truth never reaches the fit, including the motion-run command evidence.
    observed = replace(raw, runs=tuple(
        replace(run, states=[state.replace(truth=None) for state in run.states]) for run in raw.runs
    ))
    return observed


def _physical_hypothesis(rd, observed, sign):
    angles = observed.position.copy()
    index = observed.name.index(JOINT)
    angles[index] = REFERENCE_RAD + sign * angles[index]
    return observed.replace(position=angles)


def _camera_errors(rd, recording):
    """Independent corner-shift oracle for the two possible signs."""
    before, after = (recording.captures[tag] for tag in ("before", "after"))
    measured = after.frame.detections[0].corners - before.frame.detections[0].corners
    mount = rd.fiducials[0]
    view = rd.camera_pose.inverse()
    preds = {}
    for sign in (1, -1):
        pixels = []
        for record in (before, after):
            physical = _physical_hypothesis(rd, record.joint_state, sign)
            placed = mount.transformed(view @ rd.tool_pose(physical), rd.intrinsics.header.frame_id)
            pixels.append(rd.intrinsics.project(placed.corners_in_parent()))
        mismatch = measured - (pixels[1] - pixels[0])
        preds[sign] = float(np.sqrt(np.mean(np.sum(mismatch * mismatch, axis=1))))
    return preds


def _torque_evidence(rd, recording):
    before = recording.captures["before"].joint_state
    # The surveyed gravity direction has the same sign under either small pose perturbation.
    survey = JointState(name=rd.sign_reference_pose.joint_names, position=rd.sign_reference_pose.positions)
    predicted = rd.gravity_effort(survey)[JOINT]
    measured = before.effort[before.name.index(JOINT)]
    assert abs(predicted) > 0.5 and abs(measured) > 0.1
    return (1 if measured * predicted > 0 else -1), float(measured)


@cache
def _measured_worlds():
    plan, rd = acceptance_plan()
    return rd, {sign: _capture(plan, rd, sign) for sign in (1, -1)}


@pytest.mark.parametrize("sign", (1, -1))
def test_both_hidden_wire_signs_need_agreeing_torque_and_camera(sign):
    from robot_skills.skills.home.sign_check import identify_sign

    rd, worlds = _measured_worlds()
    recording = worlds[sign]
    errors = _camera_errors(rd, recording)
    torque_sign, torque_nm = _torque_evidence(rd, recording)
    print(f"hidden {sign:+d}: board holding effort {torque_nm:+.6f} N·m, "
          f"camera shift errors {errors[1]:.6f}/{errors[-1]:.6f} px (+/−)")
    assert torque_sign == sign
    assert errors[sign] < 0.5 and errors[-sign] > 3.0
    verdict = identify_sign(rd, recording)
    assert isinstance(verdict, SignVerdict)
    assert (verdict.joint, verdict.ok, verdict.verdict, verdict.sign) == (JOINT, True, "agree", sign)


def test_opposite_physical_camera_frame_is_refused_when_torque_still_agrees_with_truth():
    from robot_skills.skills.home.sign_check import identify_sign

    rd, worlds = _measured_worlds()
    original, opposite = worlds[1], worlds[-1]
    after = original.captures["after"]
    # WHY use genuine opposite-motion pixels. Missing tags could only test unobserved.
    bad_frame = opposite.captures["after"].frame.replace(header=after.frame.header)
    sabotaged = replace(original, captures={**original.captures, "after": replace(after, frame=bad_frame)})
    errors = _camera_errors(rd, sabotaged)
    torque_sign, torque_nm = _torque_evidence(rd, sabotaged)
    print(f"camera mutation: holding effort {torque_nm:+.6f} N·m, "
          f"camera shift errors {errors[1]:.6f}/{errors[-1]:.6f} px (+/−)")
    assert torque_sign == 1
    assert errors[-1] < errors[1] / 4.0 and errors[1] > 3.0
    verdict = identify_sign(rd, sabotaged)
    assert (verdict.joint, verdict.ok, verdict.verdict, verdict.sign) == (JOINT, False, "disagree", None)


def test_wrong_torque_sign_is_refused_even_when_camera_still_agrees_with_truth():
    from robot_skills.skills.home.sign_check import identify_sign

    def reversed_effort(state):
        effort = state.effort.copy()
        effort[state.name.index(JOINT)] *= -1
        return state.replace(effort=effort)

    rd, worlds = _measured_worlds()
    original = worlds[1]
    sabotaged = replace(
        original,
        captures={tag: replace(record, joint_state=reversed_effort(record.joint_state))
                  for tag, record in original.captures.items()},
        runs=tuple(replace(run, states=[reversed_effort(state) for state in run.states]) for run in original.runs),
    )
    assert _camera_errors(rd, sabotaged)[1] < 0.5
    assert _torque_evidence(rd, sabotaged)[0] == -1
    verdict = identify_sign(rd, sabotaged)
    assert (verdict.joint, verdict.ok, verdict.verdict, verdict.sign) == (JOINT, False, "disagree", None)
