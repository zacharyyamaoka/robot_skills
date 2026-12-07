"""The CalibrateConveyor subtree on the bam_fb_v2 twin over a HIDDEN conveyor: one call, and the record recovers the truth.

The cell is examples/conveyor_cell_sim.py: every touch is robot_skills' TouchOffController on sim2real's full-arm MuJoCo contact
twin (measured torque noise, the board's torque step, the one-exchange lag, the fitted cogging), the background is the real
bam_belt_background builder fed a ray-cast D435, and the conveyor is drawn per seed (height, both tilts, yaw, crown, idler
sag, both rails' faces and tops moved from CAD) and never handed to the tree. The ruler is the bed level box's (ruler v2):
the touch fit against the truth, quantity by quantity, and the joint keep-out's 2 mm hover miss.

Thresholds come from what the sim already measured, with the margin each needs (the WHY beside each):
- belt height 0.3 mm, rail faces and tops 0.3 mm: the touch fit's sim range on ruler v2 is 0.03-0.3 mm height, ~0.1 mm rails
  (bed_level_calibration_agent analysis/ruler-v2-report.md); this twin's single touches read 0.01-0.11 mm;
- tilts 0.05 deg, yaw 0.15 deg: 0.3 mm over the ~0.3 m patch is 0.06 deg; the yaw rests on two side touches 0.17 m apart;
- crown 0.3 mm; the joint keep-out's hover miss p95 0.3 mm (ruler v2's target is 0.10 mm with 16+ touches; here fewer points
  read, on a crowned and sagging belt).
The mutation test proves the ruler can fail: the same contacts moved by what a bad read or a sign error would do turn it red.

Slow (~6 min, a process per touch): skipped without the twin's stack (tests/twins.py's recipe + bam_belt_background on the path).
    <the twins.py stack, plus bam_belt_background on PYTHONPATH> -m pytest -q tests/test_calibrate_conveyor_sim.py
"""

from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco", reason="the full-arm contact twin (tests/twins.py's stack)")
pytest.importorskip("sim2real.hardware", reason="the full-arm contact twin")
pytest.importorskip("bam_belt_background", reason="the real background builder (robot_skills' dev group)")
pytest.importorskip("robot_bt", reason="robot_bt ticks the tree")

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))
import conveyor_cell_sim as S  # noqa: E402

from robot_skills.tasks.calibrate_conveyor import calibrate_conveyor  # noqa: E402

SEED = int(os.environ.get("CONVEYOR_SIM_SEED", "7"))
LIMITS = {  # quantity -> |fit - truth| allowed (the module docstring says where each comes from)
    "belt height at the reference": 0.3,
    "belt tilt across (left up)": 0.05,
    "belt tilt along": 0.05,
    "travel direction (yaw)": 0.15,
    "crown": 0.3,
    "left rail inner face (across, at the reference)": 0.3,
    "left rail top (z, at the reference)": 0.3,
    "right rail top (z, at the reference)": 0.3,
    "right rail inner face (across, at the reference)": 0.3,
}
HOVER_P95_MM = 0.3


def judged(result, conveyor) -> dict:
    """quantity -> (error, limit) for every quantity the touches OBSERVED (a rail face no touch read is not scored, and is
    listed by `unobserved`)."""
    free = set(conveyor.fit["free"])
    seen = {"right rail inner face (across, at the reference)": "right_face_v_m",
            "left rail inner face (across, at the reference)": "left_face_v_m",
            "right rail top (z, at the reference)": "right_top_w_m", "left rail top (z, at the reference)": "left_top_w_m",
            "travel direction (yaw)": "yaw_rad", "crown": "crown_m"}
    return {r["quantity"]: (abs(r["error"]), LIMITS[r["quantity"]]) for r in result["table"]
            if r["quantity"] in LIMITS and (r["quantity"] not in seen or seen[r["quantity"]] in free)}


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    work = tmp_path_factory.mktemp("conveyor_sim")
    cell = S.SimConveyorCell(SEED, workdir=work / "cell", record_dir=work / "record",
                             workers=int(os.environ.get("CONVEYOR_SIM_WORKERS", "5")))
    first = calibrate_conveyor(cell)
    flown = cell.touches_flown
    again = calibrate_conveyor(cell, first.to_dict())
    return {"cell": cell, "first": first, "again": again, "flown_first": flown, "flown_again": cell.touches_flown - flown,
            "score": S.score(cell.world, first.conveyor), "work": work}


def test_one_call_captures_feels_fits_and_writes_the_record(runs):
    first = runs["first"]
    assert first.result == "SUCCESS", first.last_error
    assert first.ran == ("CaptureBackground", "NewestBackground", "FeelConveyor", "FitConveyor")
    record = Path(first.conveyor.record)
    doc = json.loads(record.read_text())
    assert doc["schema"] == "bam-calibration-evidence/1" and [s["id"] for s in doc["sources"]] == ["depth", "touch"]
    for name in ("belt_joint_space.json", "arm_poses.json", "cad_belt.urdf", "fit_touch.urdf", "fit_depth.urdf", "depth_mm.png",
                 "background.png", "depth_points_base.npy", "touches.json", "truth_belt.urdf"):
        assert (record.parent / name).exists(), name


def test_a_second_run_on_valid_captures_touches_nothing(runs):
    assert runs["again"].result == "SUCCESS" and runs["again"].ran == ("FitConveyor",)
    assert runs["flown_again"] == 0 and runs["flown_first"] > 0


def test_many_spots_and_the_rails_were_touched_and_every_contact_has_its_joints(runs):
    conveyor = runs["first"].conveyor
    touches = json.loads((Path(conveyor.record).parent / "touches.json").read_text())
    contacts = [t for t in touches["touches"] if t["contact_s_m"] is not None and not t.get("rejected")]
    assert contacts and all(t["q_contact_rad"] and len(t["q_contact_rad"]) == 7 for t in contacts)
    assert conveyor.touches.get("belt", 0) >= 9                    # a 3-point plane is what Zach asked to get past
    assert conveyor.touches.get("rail_left_top", 0) >= 1 and conveyor.touches.get("rail_left_side", 0) >= 2
    js = json.loads(Path(conveyor.joint_space).read_text())
    assert js["schema"] == "bam-belt-joint-space/1" and len(js["every_contact"]) == len(contacts)


def test_the_record_recovers_the_hidden_conveyor(runs):
    result, conveyor = runs["score"], runs["first"].conveyor
    S.print_score(result)
    bad = {q: e for q, (e, limit) in judged(result, conveyor).items() if e > limit}
    assert not bad, f"over the limit: {bad}"
    for must in ("belt height at the reference", "belt tilt across (left up)", "belt tilt along",
                 "left rail inner face (across, at the reference)", "left rail top (z, at the reference)", "travel direction (yaw)"):
        assert must in judged(result, conveyor), f"{must} was not observed"
    assert result["hover"]["p95_mm"] <= HOVER_P95_MM, result["hover"]


def test_the_ruler_goes_red_when_the_contacts_are_wrong(runs, tmp_path):
    """Mutation: the same contacts, moved as a bad read would move them (every belt tip 0.6 mm high; every side tip read on the
    wrong side of the claw, 3 mm early), refit through the same writer: the ruler must turn red."""
    from robot_skills.tasks.conveyor_record import fit_and_record

    cell, conveyor = runs["cell"], runs["first"].conveyor
    touch_set = json.loads((Path(conveyor.record).parent / "touches.json").read_text())

    class NoSideReread:     # the kinematics without contact_point: the side tips stay where the mutation put them
        def __init__(self, rd):
            self.rd = rd

        def __getattr__(self, name):
            if name == "contact_point":
                raise AttributeError(name)
            return getattr(self.rd, name)

    for label, mutate, kin in (
            ("belt +0.6 mm", lambda t: t["surface"] == "belt" and t.__setitem__("tip_nominal_m", [*t["tip_nominal_m"][:2], t["tip_nominal_m"][2] + 6e-4]), S.FivebarNominal(S.HOME)),
            ("sides 3 mm early", lambda t: t["surface"].endswith("_side") and t.__setitem__(
                "tip_nominal_m", (np.asarray(t["tip_nominal_m"]) - 0.003 * np.asarray(t["approach_dir"])).tolist()),
             NoSideReread(S.FivebarNominal(S.HOME)))):
        bad = copy.deepcopy(touch_set)
        for t in bad["touches"]:
            if t.get("q_contact_rad"):
                mutate(t)
        out = fit_and_record(tmp_path / label.replace(" ", "_"), nominal=S.nominal(), touch_set=bad, kinematics=kin)
        verdict = judged(S.score(cell.world, out), out)
        assert any(e > limit for e, limit in verdict.values()), f"{label}: the ruler stayed green {verdict}"
