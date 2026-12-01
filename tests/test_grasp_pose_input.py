"""Device-free acceptance for one candidate from Grasp Agent's ranked output.

Run from the lane with the runner described in tests/twins.py.
Grasp Agent 1acd39c:OBJECTIVES.md §1 publishes GraspPose as its output type.
This fixture uses that type's JSON wire shape and a hand-computed rotation oracle.
The pinned carrier stores aggregate scorecards, so the candidate values are synthetic.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

from purity import names_in
from robot_msgs.geometry import Quaternion
from robot_msgs.manipulation import GraspPose


def _candidate(center=(0.42831, -0.17362, 0.09245)):
    """One JSON-safe GraspPose mapping from the documented ranked output."""
    return {
        "_type": "manipulation/GraspPose",
        "pose": {
            "_type": "geometry/Pose",
            "position": {"_type": "geometry/Point", **dict(zip(("x", "y", "z"), center, strict=True))},
            "orientation": {"_type": "geometry/Quaternion", "x": 0.2, "y": -0.4, "z": 0.4, "w": 0.8},
        },
        "width": 0.02375,
        "pre_grasp_width": 0.06425,
        "score": 0.8125,
        "object_id": "item-17",
        "header": {"_type": "std/Header", "stamp": 123.125, "frame_id": "base_link", "meta": {}},
    }


# The quaternion is ROS xyzw. These columns are the three tool axes expressed in the parent frame.
_ROTATION = np.array([[0.36, -0.80, -0.48], [0.48, 0.60, -0.64], [0.80, 0.00, 0.60]])


def _verify_message(result, expected_center):
    assert isinstance(result, GraspPose)
    center_error = float(np.linalg.norm(result.pose.position.as_array() - expected_center))
    rotation_error = float(np.max(np.abs(result.pose.to_matrix()[:3, :3] - _ROTATION)))
    widths_error = max(abs(result.width - 0.02375), abs(result.pre_grasp_width - 0.06425))
    assert center_error <= 1e-12, f"grasp centre error {center_error:.9g} m"
    assert rotation_error <= 1e-12, f"grasp orientation matrix error {rotation_error:.9g}"
    assert widths_error <= 1e-12, f"jaw gap unit error {widths_error:.9g} m"
    assert result.score == 0.8125
    assert result.object_id == "item-17"
    assert result.header.frame_id == "base_link"
    assert result.header.stamp == 123.125
    return center_error, rotation_error, widths_error


def acceptance_plan():
    """The dispatcher serializes this pure adapter output across two processes."""
    from robot_skills.skills.pick_place.inputs.grasp_pose import grasp_pose_input

    return grasp_pose_input(_candidate()), None


@pytest.mark.parametrize("center", [(0.42831, -0.17362, 0.09245), (9.42831, -5.17362, 3.09245)],
                         ids=["ranked-candidate", "beyond-either-arm"])
def test_candidate_keeps_stored_geometry_even_beyond_arm_reach(center):
    from robot_skills.skills.pick_place.inputs.grasp_pose import grasp_pose_input

    source = _candidate(center)
    before = json.dumps(source, sort_keys=True)
    result = grasp_pose_input(MappingProxyType(source))
    center_error, rotation_error, widths_error = _verify_message(result, center)
    assert json.dumps(source, sort_keys=True) == before
    other = grasp_pose_input(json.loads(before))
    assert json.dumps(result.to_dict(), sort_keys=True) == json.dumps(other.to_dict(), sort_keys=True)
    print(f"centre error {center_error * 1000:.9g} mm, orientation matrix error {rotation_error:.9g}, "
          f"jaw gap error {widths_error * 1000:.9g} mm")


def test_adapter_imports_no_devices_or_backends():
    from robot_skills.skills.pick_place.inputs import grasp_pose

    hardware, backends = names_in(Path(grasp_pose.__file__).read_text())
    assert not hardware and not backends


def test_oracle_rejects_quaternion_order_and_gap_unit_mutations():
    source = _candidate()
    center = (0.42831, -0.17362, 0.09245)
    stock = GraspPose.from_dict(source)
    _verify_message(stock, center)
    xyzw = stock.pose.orientation
    reordered = Quaternion(x=xyzw.w, y=xyzw.x, z=xyzw.y, w=xyzw.z)
    wrong_rotation = stock.replace(pose=stock.pose.replace(orientation=reordered))
    wrong_gaps = stock.replace(width=stock.width * 1000, pre_grasp_width=stock.pre_grasp_width * 1000)
    with pytest.raises(AssertionError, match="orientation matrix error"):
        _verify_message(wrong_rotation, center)
    with pytest.raises(AssertionError, match="jaw gap unit error"):
        _verify_message(wrong_gaps, center)
