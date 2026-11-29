"""Resolve power-up whole-turn corrections from a relative probe and fiducial observations."""

from __future__ import annotations

import math
from itertools import product
from numbers import Integral
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from robot_models.results import TurnResolution
    from robot_msgs.control import HwCommandSequence
    from robot_msgs.control.recording import Recording
    from robot_msgs.robot import RobotConfig


_PROBE_POSES = (("rest", 0), ("positive", 1), ("negative", -1))
_SETTLE_SPEED = 0.040
_SETTLE_DWELL = 0.1
_PROBE_SETTLE_S = 0.55
_PROBE_TIMEOUT_S = 4.0
_PROBE_SPAN_LIMIT = math.radians(5)
# The donor's 2° request needs at least half its travel to count as a nudge.
_MIN_SIGNED_TRAVEL = math.radians(1)
# This camera-space ruler is for surveyed geometry and rectified corner detections.
_MAX_RESIDUAL_PX = 0.8
_WINNER_MARGIN_PX = 0.25


def crank_probe_sequence(rd: Any, config: RobotConfig, camera: str) -> HwCommandSequence:
    """Hold at measured rest and bias the declared crank in both directions before looking.

    The nominal description names the driven crank and its feed-forward budget.
    Its joint limits must supply a finite effort cap for every held axis.
    """
    from robot_msgs.control import (
        Capture, Condition, Elapsed, FailWhen, HwCommandSequence, HwStep, JointCommand, JointCommandSequence, Settled,
    )
    from robot_msgs.control.primitives import Command, Drift

    names = tuple(config.joints.names)
    if not names or rd.probe_joint not in names:
        raise ValueError("crank probe joint is absent from the configured joint lane")
    if camera == "arm":
        raise ValueError("crank probe camera and arm must have distinct addresses")
    limits = rd.joint_limits()
    if set(names) != set(limits.joint_names):
        raise ValueError("crank probe needs the same joint axes in the configuration and nominal description")
    limits = limits.select(names)
    caps = limits.max_effort
    if caps is None or any(not math.isfinite(cap) or cap <= 0 for cap in caps):
        raise ValueError("crank probe needs a finite positive effort cap on every joint")
    bias = float(rd.probe_effort_nm)
    if not 0 < bias <= caps[names.index(rd.probe_joint)]:
        raise ValueError("crank probe effort must be positive and within the joint effort limit")

    steps = []
    for tag, direction in _PROBE_POSES:
        # WHY start each hold from measured position: a whole-turn encoder latch
        # makes an absolute target unsafe until the camera has resolved the map.
        commands = tuple(
            JointCommand.hold(name, max_effort=cap,
                              feedforward_effort=direction * bias if name == rd.probe_joint else 0.0)
            for name, cap in zip(names, caps, strict=True)
        )
        settled = Condition(
            (Elapsed(duration=_PROBE_SETTLE_S), Settled(joints=names, speed=_SETTLE_SPEED, dwell=_SETTLE_DWELL)),
            fail=(FailWhen(Drift(rd.probe_joint, max=_PROBE_SPAN_LIMIT), "crank probe exceeded its relative travel"),),
            timeout=_PROBE_TIMEOUT_S, name=f"settle crank probe {tag}",
        )
        approach = JointCommandSequence(joint_names=names, steps=(Command(commands), settled), name=f"crank probe {tag}")
        steps.extend((HwStep("arm", approach), HwStep(camera, Capture(tag))))

    # WHY remove the last bias: leave the crank held with no continuing probe effort.
    hold = Command(tuple(JointCommand.hold(name, max_effort=cap) for name, cap in zip(names, caps, strict=True)))
    steps.append(HwStep("arm", JointCommandSequence(joint_names=names, steps=(hold,), name="clear crank probe bias")))
    return HwCommandSequence({"arm": "joints", camera: "camera"}, tuple(steps), name="power-up crank probe")


def identify_turns(rd: Any, recording: Recording) -> TurnResolution:
    """Find the signed correction that projects the mounted markers in every settled view.

    The description supplies the candidate turns, output angle per rotor revolution,
    nominal tool FK, surveyed camera pose, rectified intrinsics and tool-frame
    fiducial mounts. Camera and encoder stamps must share a clock. The description
    can supply a validated maximum pairing skew as `turn_capture_skew_s`.
    """
    import numpy as np

    from robot_models.results import TurnResolution

    limits = rd.joint_limits()
    names = limits.joint_names
    if not names or recording.status != "done":
        return TurnResolution(detail=f"crank probe did not complete: {recording.reason}", ambiguous=names)

    try:
        if rd.probe_joint not in names:
            raise ValueError("crank probe joint is absent from the description")
        turn_pitch = np.array([float(rd.rotor_turn_rad[name]) for name in names])
        if not np.all(np.isfinite(turn_pitch) & (turn_pitch > 0)):
            raise ValueError("each joint needs a finite positive rotor turn")
        options = tuple(rd.turn_options)
        if not options or any(isinstance(turn, bool) or not isinstance(turn, Integral) for turn in options):
            raise ValueError("whole-turn hypotheses must be integers")
        observations = _observations(rd, recording, names)
        crank = [state.position_of(rd.probe_joint) for state, _, _ in observations]
        travel = {"positive": crank[1] - crank[0], "negative": crank[2] - crank[1]}
        # WHY qualify directions individually: a loaded or locked crank can
        # move the same way under both biases, as the donor observed at the fold.
        witnessed = tuple(tag for tag, direction in _PROBE_POSES[1:]
                          if direction * travel[tag] >= _MIN_SIGNED_TRAVEL)
        if not witnessed or max(crank) - min(crank) > _PROBE_SPAN_LIMIT:
            raise ValueError("settled crank readings do not show a bounded nudge in either requested direction")
    except (KeyError, ValueError) as error:
        return TurnResolution(detail=str(error), ambiguous=names)

    reported = np.stack([state.position for state, _, _ in observations])
    options = np.array(sorted({int(turn) for turn in options}))
    shifted = reported[:, :, None] + turn_pitch[None, :, None] * options
    # Each correction must put all the measured poses inside the nominal joint limits.
    allowed = np.ones(shifted.shape[1:], dtype=bool)
    if limits.min_position is not None:
        allowed &= np.all(shifted >= limits.min_position[None, :, None], axis=0)
    if limits.max_position is not None:
        allowed &= np.all(shifted <= limits.max_position[None, :, None], axis=0)
    choices = [options[axis] for axis in allowed]

    camera_from_base = rd.camera_pose.inverse()
    best, runner_up = None, math.inf
    for candidate in product(*choices):
        offset = np.array(candidate) * turn_pitch
        errors = _camera_errors(rd, observations, camera_from_base, offset)
        if errors is None:
            continue
        score = float(np.sqrt(np.mean(np.square(errors))))
        if best is None or score < best[0]:
            runner_up = math.inf if best is None else best[0]
            best = score, candidate, errors
        elif score < runner_up:
            runner_up = score

    if best is None:
        return TurnResolution(detail="no whole-turn candidate closes and projects in all probe views", ambiguous=names)
    score, candidate, errors = best
    evidence = {"rms_px": score, "view_rms_px": errors, "qualified_nudges": witnessed,
                "crank_travel_deg": {tag: math.degrees(angle) for tag, angle in travel.items()}}
    if math.isfinite(runner_up):
        evidence["runner_up_rms_px"] = runner_up
    # WHY check every view as well as the winner's margin: several agreeable
    # images must not wash out a contradictory observation or break a fit tie.
    if max(errors) > _MAX_RESIDUAL_PX:
        return TurnResolution(detail="camera disagrees with every whole-turn candidate", ambiguous=names, evidence=evidence)
    if runner_up - score < _WINNER_MARGIN_PX:
        return TurnResolution(detail="camera cannot distinguish competing whole-turn candidates",
                              ambiguous=names, evidence=evidence)
    turns = dict(zip(names, map(int, candidate), strict=True))
    return TurnResolution(ok=True, turns=turns, detail="settled camera views agree on the whole turns", evidence=evidence)


def _observations(rd, recording, names):
    """Pair each planned look with its named, settled joint sample."""
    import numpy as np

    from robot_msgs.fiducial import FiducialArray

    intrinsics = rd.intrinsics
    if not intrinsics.header.frame_id or np.any(intrinsics.d):
        raise ValueError("crank probe needs named, rectified camera intrinsics")
    fiducials = tuple(rd.fiducials)
    mount_frames = {mount.frame_id for mount in fiducials}
    mounts = {mount.key: mount.corners_in_parent() for mount in fiducials}
    if len(mount_frames) != 1 or "" in mount_frames or len(mounts) != len(fiducials):
        raise ValueError("crank probe needs unique surveyed markers in one named tool frame")
    skew = float(getattr(rd, "turn_capture_skew_s", 0.0))
    if not math.isfinite(skew) or skew < 0:
        raise ValueError("crank probe clock tolerance must be finite and non-negative")
    last_stamp = -math.inf
    observations = []
    for tag, _ in _PROBE_POSES:
        capture = recording.captures.get(tag)
        if capture is None or not isinstance(capture.frame, FiducialArray) or capture.joint_state is None:
            raise ValueError(f"{tag}: missing camera or joint evidence")
        frame, state = capture.frame, capture.joint_state
        if frame.header.frame_id != intrinsics.header.frame_id:
            raise ValueError(f"{tag}: camera optical frame disagrees with the nominal intrinsics")
        if not (math.isfinite(capture.stamp) and capture.stamp > last_stamp
                and frame.header.stamp == capture.stamp
                and math.isclose(state.header.stamp, capture.stamp, rel_tol=0.0, abs_tol=skew)):
            raise ValueError(f"{tag}: camera and encoders need distinct, synchronized capture times")
        last_stamp = capture.stamp
        if capture.settle_residual is None or not 0 <= capture.settle_residual <= _SETTLE_SPEED:
            raise ValueError(f"{tag}: capture lacks a stationary witness")
        state = state.select(names)
        if not np.all(np.isfinite(state.position)):
            raise ValueError(f"{tag}: crank probe requires finite joint readings")
        matched = tuple(detection for detection in frame if detection.key in mounts)
        if not matched:
            raise ValueError(f"{tag}: camera has no matching tool markers")
        if len({detection.key for detection in matched}) != len(matched):
            raise ValueError(f"{tag}: a tool marker has conflicting detections")
        matched = sorted(matched, key=lambda detection: detection.key)
        observations.append((state, np.concatenate([mounts[detection.key] for detection in matched]),
                             np.concatenate([detection.corners for detection in matched])))

    return tuple(observations)


def _camera_errors(rd, observations, camera_from_base, offset):
    """Per-view RMS pixel residual, or None for an impossible pose."""
    import numpy as np

    errors = []
    for state, corners, pixels in observations:
        try:
            camera_from_tool = camera_from_base @ rd.tool_pose(state.replace(position=state.position + offset))
        except ValueError:
            # The description owns the working-branch FK and its closure constraints.
            return None
        pose = camera_from_tool.to_matrix()
        points = corners @ pose[:3, :3].T + pose[:3, 3]
        if not np.all(np.isfinite(points)) or np.any(points[:, 2] <= 0):
            return None
        residual = rd.intrinsics.project(points) - pixels
        error = float(np.sqrt(np.mean(np.square(residual))))
        if not math.isfinite(error):
            return None
        errors.append(error)
    return tuple(errors)


__all__ = ["crank_probe_sequence", "identify_turns"]
