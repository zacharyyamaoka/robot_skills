"""Per-model preflight (2026-12-11, lane "North Shore M2 (Calibrated) in sim"; decision record in docs/peps).

- every model that contains an arm or a servo keeps today's bringup exactly: the committed trees of the arm models are
  byte-identical to the ones before this change, and a failing arm PreflightCheck still refuses every arm gate;
- a cell with no arm (staircase_cell, baler_cell) is brought up by its OWN controller preflight (its supply voltage, its
  controller's identity, its e-stop/interlock when its description has one): never the arm's homing or warm-up ramp;
  failing it refuses that cell's gates; passing it records them even while the arm cannot cold-home;
- a line's own bringup gate (L2) is a composition of its children's stored C2 and ticks no preflight of its own.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

pytest.importorskip("robot_behaviour_tree")

from robot_behaviour_tree import session  # noqa: E402
from robot_skills.tasks.acceptance import run_acceptance_test  # noqa: E402
from robot_skills.tasks.acceptance.models import MODELS, NORTH_SHORE, walk  # noqa: E402
from robot_skills.tasks.acceptance.tree import all_model_xml, generate, tree_id  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BEFORE = "855a873"  # robot_skills main before the per-model preflight
TREES = "src/robot_skills/tasks/acceptance/trees"
ARM_MODELS = ("servo", "pendulum", "pendulum_rack", "arm", "station", "cell", "pick_cell", "sorting_row_cell")
NS = "north_shore_transfer_station"
ARM = "sorting_line.sorting_row.station.arm"
ARM_BRINGUP = (f"{ARM}.servo.S3", f"{ARM}.servo.S4", f"{ARM}.A2", "sorting_line.sorting_row.station.ST2",
               "sorting_line.sorting_row.C2")


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("ROBOT_ACCEPTANCE", str(tmp_path / "acceptance"))
    monkeypatch.setattr(session, "STATE_ROOT", tmp_path / "bt")


def _before(name: str) -> str | None:
    out = subprocess.run(["git", "-C", str(ROOT), "show", f"{BEFORE}:{TREES}/{name}"], capture_output=True, text=True)
    return out.stdout if out.returncode == 0 else None


@pytest.mark.parametrize("model_name", ARM_MODELS)
def test_every_arm_model_tree_is_byte_identical_to_before(model_name):
    name = f"{tree_id(model_name)}.xml"
    before = _before(name)
    if before is None:
        pytest.skip(f"robot_skills {BEFORE} not in this clone")
    assert all_model_xml()[name] == before


def test_models_with_an_arm_keep_the_arm_preflight_and_cells_without_one_have_their_own():
    assert {m.name for m in MODELS.values() if m.preflight == "PreflightCheck"} >= set(ARM_MODELS)
    assert MODELS["staircase_cell"].preflight == MODELS["baler_cell"].preflight == "CellPreflightCheck"
    assert MODELS["line"].preflight == MODELS["sorting_line"].preflight == ""  # a composition: no preflight


def test_a_cell_without_an_arm_never_ticks_the_arm_preflight():
    xml = all_model_xml()
    for name in ("StaircaseCellAcceptance.xml", "BalerCellAcceptance.xml"):
        assert "PreflightCheck" in xml[name] and 'SubTree ID="PreflightCheck"' not in xml[name], name
        for leaf in ("CheckCellSupply", "CheckCellIdentity", "CheckCellInterlock"):
            assert f"<{leaf} " in xml[name], (name, leaf)
    north_shore = generate(NORTH_SHORE)
    assert north_shore.count('<SubTree ID="PreflightCheck" _autoremap') == 1  # the arm's, once, at the head of bringup


class Facility:
    """North Shore on a stub: the arm cannot home (refused, as the sim lane's bridge), each cell answers its own
    preflight from `cells` ({cell path: status dict, or an exception to raise})."""

    acceptance_mode = "twin"
    motion_refused = "the arm's cold home is not run here"

    def __init__(self, cells):
        self.cells, self.asked, self.preflights = cells, [], []

    def home(self):
        return False

    def calibrate(self):
        return False

    def execute_joint_trajectory(self, name, time_factor):
        return {"ok": False}

    def cell_preflight(self, cell):
        self.preflights.append(cell)
        answer = self.cells[cell]
        if isinstance(answer, Exception):
            raise answer
        return answer

    def run_gate(self, gate_id):
        self.asked.append(gate_id)
        return {"status": "pass", "evidence": {"measured": 1.0}}


GOOD = {"supply_v": 575.0, "supply_min_v": 517.5, "supply_max_v": 632.5, "identity_ok": True, "interlock": None}
LIFT = {**GOOD, "interlock": "closed"}


def _run(cells, only):
    driver = Facility(cells)
    result = run_acceptance_test((NS, "transfer_station"), robot=driver, only=only, save=False)
    return driver, {g.id: g for g in result.gates}


def test_a_failing_arm_preflight_still_refuses_every_arm_gate():
    driver, gates = _run({"sorting_line.baler": GOOD, "sorting_line.staircase_up": LIFT},
                         (*ARM_BRINGUP, "sorting_line.baler.C2"))
    for gate in ARM_BRINGUP:
        assert gates[gate].status == "not_run", (gate, gates[gate].status)
        assert gate not in driver.asked
    assert "PreflightCheck failed" in gates[f"{ARM}.servo.S3"].evidence["reason"] or any(
        "PreflightCheck failed" in gates[g].evidence.get("reason", "") for g in ARM_BRINGUP)


def test_a_cell_with_a_passing_own_preflight_records_while_the_arm_cannot_cold_home():
    driver, gates = _run({"sorting_line.baler": GOOD, "sorting_line.staircase_up": LIFT},
                         (f"{ARM}.A2", "sorting_line.baler.C2", "sorting_line.staircase_up.C2"))
    assert gates["sorting_line.baler.C2"].status == "pass" and "sorting_line.baler.C2" in driver.asked
    assert gates["sorting_line.staircase_up.C2"].status == "pass"
    assert gates[f"{ARM}.A2"].status == "not_run" and f"{ARM}.A2" not in driver.asked
    assert set(driver.preflights) == {"sorting_line.baler", "sorting_line.staircase_up"}


@pytest.mark.parametrize("bad", [
    ConnectionError("the baler controller answers nothing"),  # absent controller: the must-fail control
    {**GOOD, "identity_ok": False},
    {**GOOD, "supply_v": None},
    {**GOOD, "supply_v": 400.0},
    {k: v for k, v in GOOD.items() if k != "interlock"},  # the driver must say whether there is one
    {**GOOD, "interlock": "open"},
])
def test_a_cell_with_a_failing_own_preflight_is_refused(bad):
    driver, gates = _run({"sorting_line.baler": bad, "sorting_line.staircase_up": LIFT}, ("sorting_line.baler.C2",))
    gate = gates["sorting_line.baler.C2"]
    assert gate.status != "pass" and "sorting_line.baler.C2" not in driver.asked
    assert "CellPreflightCheck failed" in gate.evidence["reason"]
    assert gate.status == "fail"  # a read-only preflight that failed is a fail; the arm's motion refusal never excuses it


def test_l2_composes_without_a_preflight_of_its_own():
    driver, gates = _run({}, ("sorting_line.L2",))
    assert "sorting_line.L2" in driver.asked and gates["sorting_line.L2"].status == "pass"
    assert driver.preflights == []


def test_mock_run_of_a_cell_without_an_arm_passes_its_bringup():
    baler = next(n for n in walk(NORTH_SHORE) if n.model == "baler_cell")
    result = run_acceptance_test(baler, save=False)
    assert [g.status for g in result.gates if g.id == "C2"] == ["pass"]
