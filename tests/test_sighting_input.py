"""Device-free acceptance for adapting recorded belt looks into typed sightings.

Run with tests/twins.py's environment. The recorded excerpts come from bam_ws
c9014aeb5 under src/dev/bam_rack_twin. The payload schema is the one emitted
by hardware/belt_look.py at 0c82dc0e7.
"""

from __future__ import annotations

import ast
from copy import deepcopy
import json
from pathlib import Path

import pytest

from purity import names_in
from robot_msgs.vision import Sighting


# docs/grasp_shift_1118/inputs/look_pill1_173111.json, with unrelated camera
# metadata and item geometry omitted. The legacy field is a plane-frame alias.
RECORDED_LOOK = json.loads('''
{
    "schema": "bam-rack-twin/belt-look/1",
    "utc": "2026-11-18T17:31:19Z",
    "frame": "the camera pose's frame (pick_loop_v1's plane frame: x toward J2, y down, z toward the side D435); see frames",
    "frames": {
        "centre_arm_base_m": "centre_plane_m in the arm base frame (base_link, z up): repick's own full_arm_pan.plane_to_base, the frame of hover.json's item_centre_base; THIS is what --sighting-near X,Y takes",
        "centre_base_m": "DEPRECATED alias of centre_plane_m (misnamed: it is the plane frame)"
    },
    "items": [
        {"item": "clear_vial", "centre_arm_base_m": [-0.3661, -0.0213, -0.6574]},
        {"item": "clear_vial", "centre_arm_base_m": [-0.1846, 0.1736, -0.6634]},
        {"item": "amber_bottle", "centre_arm_base_m": [-0.0701, 0.0993, -0.6647]}
    ],
    "targets": [
        {"id": "item_1", "item": "belt_items_unknown", "centre_arm_base_m": [-0.2082, 0.0418, -0.6665], "centre_plane_m": [0.1414, 0.6203, -0.1917], "refusals": []},
        {"id": "item_2", "item": "amber_bottle", "centre_arm_base_m": [-0.0701, 0.0993, -0.6648], "centre_plane_m": [0.0032, 0.6134, -0.2492], "refusals": []},
        {"id": "item_3", "item": "clear_vial", "centre_arm_base_m": [-0.1846, 0.1736, -0.6628], "centre_plane_m": [0.1177, 0.6130, -0.3235], "refusals": []},
        {"id": "item_4", "item": "clear_vial", "centre_arm_base_m": [-0.3661, -0.0213, -0.6586], "centre_plane_m": [0.2992, 0.6083, -0.1286], "refusals": [
            {"name": "BELT_RESIDUAL", "value_mm": 2.3486466478383754, "limit_mm": 1.0, "why": "the belt at its footprint stands +2.35 mm over the measured belt plane (its top 29.5 mm over the plane, 27.2 over its own belt), over 1 mm: the close's 3 mm floor stands on that plane"}
        ]},
        {"id": "item_5", "item": "belt_items_unknown", "centre_arm_base_m": [0.0264, 0.2284, -0.6688], "centre_plane_m": [-0.0933, 0.6196, -0.3783], "refusals": [
            {"name": "AT_FRAME_EDGE", "value_mm": null, "limit_mm": null, "sides": ["top"], "why": "AT_FRAME_EDGE: it lies wholly past the belt span the look measures at the belt span's top (the frame's top edge or the rows under it too dark to tell belt from item), so only part of it is seen - its size and centre are a part's. Step the belt to bring it whole into view, then look again"}
        ]},
        {"id": "item_6", "item": "belt_items_unknown", "centre_arm_base_m": [-0.2321, 0.2017, -0.6688], "centre_plane_m": [0.1654, 0.6267, -0.3516], "refusals": [
            {"name": "AT_FRAME_EDGE", "value_mm": null, "limit_mm": null, "sides": ["top"], "why": "AT_FRAME_EDGE: it runs on 3874 px past the belt span at the belt span's top (the frame's top edge or the rows under it too dark to tell belt from item), so only part of it is seen - its size and centre are a part's. Step the belt to bring it whole into view, then look again"}
        ]}
    ],
    "refused": null
}
''')

# The arm-base measurements transcribed separately from the look. Keep the
# coordinate ruler independent of the rows supplied to the converter.
ARM_BASE_CENTRES = (
    (-0.2082, 0.0418, -0.6665),
    (-0.0701, 0.0993, -0.6648),
    (-0.1846, 0.1736, -0.6628),
    (-0.3661, -0.0213, -0.6586),
    (0.0264, 0.2284, -0.6688),
    (-0.2321, 0.2017, -0.6688),
)
RECORD_STAMP = 1795023079.0


def _check_arm_base(sighting):
    assert sighting.base_frame == "base_link"
    assert tuple(row["id"] for row in sighting.items) == tuple(f"item_{rank}" for rank in range(1, 7))
    for item, expected in zip(sighting.items, ARM_BASE_CENTRES, strict=True):
        assert tuple(item["centre_arm_base_m"]) == pytest.approx(expected, rel=0, abs=1e-12), "arm base centre"


def acceptance_plan():
    """Return the device-free input message for the dispatcher's byte check."""
    from robot_skills.skills.pick_place.inputs.sighting import sighting_from_look

    return sighting_from_look(deepcopy(RECORDED_LOOK)), None


def test_recorded_look_preserves_ranked_arm_base_items_and_named_refusals():
    from robot_skills.skills.pick_place.inputs.sighting import sighting_from_look

    look = deepcopy(RECORDED_LOOK)
    sighting = sighting_from_look(look)
    assert isinstance(sighting, Sighting)
    _check_arm_base(sighting)
    assert sighting.stamp == RECORD_STAMP
    refusals = sighting.to_dict()["refusals"]
    assert [refusal["name"] for refusal in refusals] == ["BELT_RESIDUAL", "AT_FRAME_EDGE", "AT_FRAME_EDGE"]
    recorded = [refusal for row in RECORDED_LOOK["targets"] for refusal in row["refusals"]]
    for actual, expected in zip(refusals, recorded, strict=True):
        assert {key: actual[key] for key in expected} == expected
    assert look == RECORDED_LOOK
    assert sighting.to_dict() == sighting_from_look(look).to_dict()
    assert Sighting.from_dict(sighting.to_dict()) == sighting
    max_error_m = max(abs(value - expected) for row, centre in zip(sighting.items, ARM_BASE_CENTRES, strict=True)
                      for value, expected in zip(row["centre_arm_base_m"], centre, strict=True))
    print(f"Recorded arm-base coordinate error {max_error_m:.3g} m, {len(sighting.items)} targets, {len(refusals)} named refusals")


def test_an_empty_look_is_a_valid_sighting():
    from robot_skills.skills.pick_place.inputs.sighting import sighting_from_look

    empty = dict(RECORDED_LOOK, items=[], targets=[])
    sighting = sighting_from_look(empty)
    assert isinstance(sighting, Sighting)
    assert (sighting.base_frame, sighting.stamp, sighting.items, sighting.refusals) == ("base_link", RECORD_STAMP, (), ())


def test_acquisition_refusal_retains_the_donor_code_and_reason():
    from robot_skills.skills.pick_place.inputs.sighting import sighting_from_look

    # The donor's BeltLookRefused path has no `targets` field or frame map.
    reason = "overhead camera did not return an aligned frame"
    look = {"schema": RECORDED_LOOK["schema"], "utc": RECORDED_LOOK["utc"], "camera": None,
            "items": [], "refused_kind": "camera", "refused": reason}
    sighting = sighting_from_look(look)
    assert isinstance(sighting, Sighting) and sighting.items == ()
    refusal, = sighting.refusals
    assert refusal["name"] == "camera" and refusal["why"] == reason


def test_base_frame_oracle_rejects_using_the_camera_plane_as_arm_base():
    observed = Sighting(
        items=tuple(dict(row, centre_arm_base_m=row["centre_plane_m"]) for row in RECORDED_LOOK["targets"]),
        base_frame="base_link",
        stamp=RECORD_STAMP,
    )
    with pytest.raises(AssertionError, match="arm base centre"):
        _check_arm_base(observed)


def test_input_adapter_has_no_camera_or_runner_dependencies():
    from robot_skills.skills.pick_place.inputs import sighting

    source = Path(sighting.__file__).read_text()
    assert names_in(source) == ([], [])
    parsed = ast.parse(source)
    imports = {node.module or "" for node in ast.walk(parsed) if isinstance(node, ast.ImportFrom)}
    imports.update(alias.name for node in ast.walk(parsed) if isinstance(node, ast.Import) for alias in node.names)
    assert {name.partition(".")[0] for name in imports}.isdisjoint({"cv2", "pyrealsense2", "depthai", "picamera2"})
    assert all(not name.startswith("robot_msgs.control") for name in imports)
    assert isinstance(acceptance_plan()[0], Sighting)
