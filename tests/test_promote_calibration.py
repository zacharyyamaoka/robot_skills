"""PromoteCalibration's PROPOSED file says which drives the routine could NOT identify, and why, rather than leaving them out silently
(2026-12-02). A consumer of `kt.proposed.json` must be able to tell "not identified: no pose loads it" from "never asked about", and must
never find a scale for a drive that has none.

Asked by the Codex goal audit of the CalibrateKt work (2026-12-02): "verify the published fit lists unsupported drives accurately".
Device-free and instant: the leaf is ticked on a hand-written fit.
"""

from __future__ import annotations

import json
from pathlib import Path

from robot_skills.skills.leaves import promote_calibration

_WHY_J1 = "no training pose loads it past 1.5 x its 0.7 N.m friction (largest 0.117 N.m with 0.5 kg)"

FIT = {
    "units": "true torque / the board's reported torque",
    "drives": {
        "revolute_3": {"kt_scale": None, "ci95": None, "rows": 0, "why": _WHY_J1},
        "revolute_6": {"kt_scale": 1.10, "ci95": [1.09, 1.11], "rows": 9, "why": ""},
    },
    "identified": ["revolute_6"],
}


def _promote(tmp_path: Path, fit: dict) -> dict:
    run_dir = tmp_path / "kt-run"
    run_dir.mkdir()
    blackboard: dict = {}
    status = promote_calibration.tick(blackboard, {"routine": "kt", "run_dir": str(run_dir), "fit": fit, "check": {"passed": True}})
    assert status[0] == "SUCCESS", status
    return json.loads(Path(blackboard["kt_result"]["path"]).read_text())


def test_the_proposed_kt_file_names_each_unidentified_drive_with_its_reason(tmp_path):
    proposed = _promote(tmp_path, FIT)
    assert proposed["not_identified"] == {"revolute_3": _WHY_J1}


def test_an_unidentified_drive_never_carries_a_scale_in_the_proposal(tmp_path):
    proposed = _promote(tmp_path, FIT)
    assert set(proposed["drives"]) == {"revolute_6"}
    assert proposed["drives"]["revolute_6"]["kt_scale"] == 1.10


def test_with_every_drive_identified_the_list_is_empty(tmp_path):
    fit = {**FIT, "drives": {"revolute_6": FIT["drives"]["revolute_6"]}}
    assert _promote(tmp_path, fit)["not_identified"] == {}
