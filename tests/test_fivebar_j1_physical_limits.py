"""The five-bar's grasp check lets J1 move between its PHYSICAL stops, never PEP 0048's [-30, 0] deg pan range.

Zach, 2026-12-05 (vibetracks feedback fb-99174468, on "41 % of the five-bar's grasp candidates fail IK, all on J1's pan range of
[-30, 0] deg"): "yes this is terrible. J1 should be allowed to move between the physical limits". Physical = the Fusion export's
stops, +-89.98 deg (pick_loop_agent sim_envelope.J1_CAD_STOPS_RAD).

No rack venv needed: these read the committed looks and the adapter's wiring, not bam_rack_twin.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GRASP = ROOT / "examples" / "grasp_selection"
STOP_DEG = 89.98
OLD_PAN_DEG = (-30.0, 0.0)


def _kinematics_module():
    spec = importlib.util.spec_from_file_location("grasp_selection_kinematics_j1", GRASP / "kinematics.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _fivebar_looks() -> list[tuple[Path, dict]]:
    looks = [(p, json.loads(p.read_text())) for p in sorted((GRASP / "looks").glob("*.json"))]
    return [(p, doc) for p, doc in looks if doc.get("robot") == "bam_fivebar"]


def test_the_adapters_default_j1_range_is_the_physical_stops():
    kin = _kinematics_module()
    lo, hi = (math.degrees(v) for v in kin.FIVEBAR_J1_STOPS_RAD)
    assert (lo, hi) == pytest.approx((-STOP_DEG, STOP_DEG), abs=1e-9)


def test_every_stock_fivebar_look_is_judged_at_the_physical_stops():
    looks = _fivebar_looks()
    assert looks, "no five-bar looks committed: the viewer would show the five-bar nothing"
    for path, doc in looks:
        lo, hi = (math.degrees(v) for v in doc["kinematics"]["j1_range_rad"])
        assert lo <= -STOP_DEG + 0.05 and hi >= STOP_DEG - 0.05, f"{path.name}: J1 [{lo:.2f}, {hi:.2f}] deg, not the physical stops"
        assert (round(lo, 1), round(hi, 1)) != OLD_PAN_DEG, f"{path.name}: still PEP 0048's [-30, 0] deg"


def test_no_stock_fivebar_look_carries_an_old_pan_range_rejection():
    for path, doc in _fivebar_looks():
        text = json.dumps(doc)
        assert "[-30, 0]" not in text and "[-30.0, 0.0]" not in text, f"{path.name} still records the old J1 range"


@pytest.mark.parametrize("kinematics", [{}, {"j1_range_rad": None}, None])
def test_a_look_that_names_no_j1_range_gets_the_physical_stops(monkeypatch, kinematics):
    """kinematics_for on a five-bar look without ``j1_range_rad`` builds the IK at the stops (was: bam_rack_twin's [-30, 0])."""
    kin = _kinematics_module()
    seen = []
    monkeypatch.setattr(kin, "FivebarKinematics", lambda j1=None: seen.append(j1) or object())
    doc = {"robot": "bam_fivebar"} | ({} if kinematics is None else {"kinematics": kinematics})
    kin.kinematics_for(doc)
    assert len(seen) == 1 and seen[0] is not None
    assert tuple(math.degrees(v) for v in seen[0]) == pytest.approx((-STOP_DEG, STOP_DEG))
