"""Deployment Acceptance Tests: the gate data, nesting, the verdict rule, the frozen file contract, and the tree.

The properties Zach asked of the test itself (Daily Note - Nov 30 2026, "how do we know it's good"):
- how long it takes: every gate has budget_s; a mock run's duration_s is exactly the budgets of the gates that ran;
- does it catch errors: every gate's injected fault turns that gate AND the verdict red and stops later stages
  (mutation score must be 100 %, printed below).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from robot_skills.tasks.acceptance import gates as G
from robot_skills.tasks.acceptance.models import (COMPOSITIONS, MODELS, NORTH_SHORE, Node, default_node, gates_of,
                                                  ordered, plan, walk)
from robot_skills.tasks.acceptance.result import AcceptanceResult, GateResult, SCHEMA, STAMP_FORMAT, verdict_of
from robot_skills.tasks.acceptance.tree import all_model_xml, tree_gates

robot_bt = pytest.importorskip("robot_bt", reason="robot_bt runs the tree (mock and real)")
from robot_skills.tasks.acceptance.run import READY, resolve, run_acceptance_test, run_ladder  # noqa: E402


@pytest.fixture(autouse=True)
def results_root(tmp_path, monkeypatch):
    monkeypatch.setenv("ROBOT_ACCEPTANCE", str(tmp_path / "acceptance"))
    # no installs unless a test writes some (Deployment DB's real installs.jsonl is never read here)
    monkeypatch.setenv("DEPLOYMENT_INSTALLS", str(tmp_path / "installs.jsonl"))
    return tmp_path / "acceptance"


# ---- gate data ------------------------------------------------------------------------------------------------------
def test_gate_ids_unique_per_model_and_fields_valid():
    for name in MODELS:
        ids = [g.id for g in gates_of(name)]
        assert len(ids) == len(set(ids)), name
    for gate in G.ALL:
        assert gate.stage in G.STAGES and gate.budget_s > 0 and gate.injected_fault.strip()
        assert gate.title and gate.target
    # typed models extend their base, never replace it
    for m in MODELS.values():
        if m.base:
            assert [g.id for g in gates_of(m.name)][: len(gates_of(m.base))] == [g.id for g in gates_of(m.base)]
            assert m.rung == MODELS[m.base].rung


def test_ladder_and_typed_models():
    assert G.RUNGS == ("servo", "pendulum", "arm", "station", "cell", "line", "facility")
    for name in ("staircase_cell", "sorting_row_cell", "baler_cell", "pick_cell", "sorting_line", "transfer_station"):
        assert MODELS[name].base == MODELS[name].rung
    assert {g.id for g in G.SERVO} == {f"S{i}" for i in range(1, 10)}
    assert {g.id for g in G.PENDULUM} == {f"P{i}" for i in range(1, 12)}


def test_lines_nest():
    line_in_line = Node("long", "line", "", (default_node("long/a", "sorting_line", "a"), default_node("long/b", "line", "b")))
    ids = [p.id for p in plan(line_in_line)]
    assert "a.staircase_up.C1" in ids and "b.cell.station.arm.servo.S1" in ids


# ---- nesting --------------------------------------------------------------------------------------------------------
def test_pendulum_reruns_servo_in_place_and_reads_isolated_from_child_file(results_root):
    planned = {p.id: p for p in plan(default_node("pendulum_can11", "pendulum"))}
    for gid in ("S1", "S2", "S3", "S4", "S5"):
        assert planned[f"servo.{gid}"].run == "tree" and planned[f"servo.{gid}"].subject == "pendulum_can11/servo"
    for gid in ("S6", "S7", "S8", "S9"):
        assert planned[f"servo.{gid}"].run == "stored" and planned[f"servo.{gid}"].source == "pendulum_can11/servo"
    # no child file: isolated child gates are not_run (never pass) and the verdict is amber
    alone = run_acceptance_test(("pendulum_can11", "pendulum"))
    assert alone.gate("servo.S7").status == "not_run" and alone.verdict == "amber"
    # the child's own run stores them; the pendulum then reads them, saying from where
    child = run_acceptance_test(("pendulum_can11/servo", "servo"))
    assert (results_root / "pendulum_can11/servo/latest.json").exists()
    after = run_acceptance_test(("pendulum_can11", "pendulum"))
    s7 = after.gate("servo.S7")
    assert s7.status == "pass" and s7.evidence["from"] == "pendulum_can11/servo"
    assert s7.evidence["from_stamp"] == child.stamp and after.verdict == "green"
    assert after.children[0].deployment == "pendulum_can11/servo" and after.children[0].verdict == "green"


def test_a_red_isolated_child_turns_the_parent_red():
    run_acceptance_test(("p/servo", "servo"), inject=["S7"])
    parent = run_acceptance_test(("p", "pendulum"))
    assert parent.gate("servo.S7").status == "fail" and parent.verdict == "red"


def test_north_shore_walks_the_whole_ladder_down_to_servos():
    rungs = {n.rung for n in walk(NORTH_SHORE)}
    assert rungs == {"facility", "line", "cell", "station", "arm", "servo"}
    unsigned = run_ladder("north_shore_transfer_station")[-1]
    assert unsigned.verdict == "amber"  # every gate passes, but nobody signed: a facility needs accepted_by
    assert unsigned.to_json()["verdict_reason"] == "no human sign-off (accepted_by): a facility needs one"
    assert {g.status for g in unsigned.gates} == {"pass"}
    results = run_ladder("north_shore_transfer_station", accepted_by="test sign-off")
    top = results[-1]
    assert top.deployment == "north_shore_transfer_station" and top.model == "transfer_station"
    assert top.verdict == "green" and top.mode == "mock" and top.accepted_by == "test sign-off"
    assert any(g.id.endswith("arm.servo.S1") for g in top.gates)
    assert len(results) == len(list(walk(NORTH_SHORE)))


# ---- verdict and contract -------------------------------------------------------------------------------------------
def test_verdict_rule():
    assert verdict_of(["pass", "pass"]) == "green"
    assert verdict_of(["pass", "fail", "not_run"]) == "red"
    assert verdict_of(["pass", "not_run"]) == "amber"
    assert verdict_of(["pass", "partial"]) == "amber"
    assert verdict_of([]) == "amber"  # nothing proved is never green
    assert verdict_of(["pass", "pass"], [False, True]) == "amber"  # a stale pass is never green


CONTRACT_KEYS = {"schema", "deployment", "rung", "stamp", "mode", "verdict", "duration_s", "budget_s", "counts",
                 "gates", "children", "injected", "unit"}
GATE_KEYS = {"id", "subject", "title", "stage", "status", "evidence", "duration_s", "budget_s"}


def test_contract_round_trip_and_keys(results_root):
    run_acceptance_test(("pendulum_can11/servo", "servo"))
    result = run_acceptance_test(("pendulum_can11", "pendulum"), inject=["P4"])
    files = sorted((results_root / "pendulum_can11").glob("*.json"))
    assert [f.name for f in files][-1] == "latest.json" and len(files) == 2
    data = json.loads((results_root / "pendulum_can11/latest.json").read_text())
    assert files[0].read_text() == files[1].read_text()
    assert set(data) == CONTRACT_KEYS | {"model", "verdict_reason"}  # optional, additive keys
    assert data["verdict_reason"].startswith("1 failed: P4")
    assert data["schema"] == SCHEMA == "robot_acceptance/1" and data["model"] == "pendulum"
    assert files[0].stem == data["stamp"]
    from datetime import datetime
    datetime.strptime(data["stamp"], STAMP_FORMAT)
    assert set(data["counts"]) == {"pass", "fail", "partial", "not_run"}
    assert sum(data["counts"].values()) == len(data["gates"])
    for gate in data["gates"]:
        assert GATE_KEYS <= set(gate) <= GATE_KEYS | {"measurements", "stale"}
    assert data["unit"] is None  # mock: nothing is known about a unit
    for child in data["children"]:
        assert set(child) == {"deployment", "rung", "verdict"}
    assert data["injected"] == ["P4"] and data["mode"] == "mock" and data["verdict"] == "red"
    back = AcceptanceResult.from_json(data)
    assert back.to_json() == data and back == AcceptanceResult.from_json(back.to_json())
    assert result.gate("P4") == back.gate("P4")
    # a reader without "model" (the base model) still loads
    legacy = {k: v for k, v in data.items() if k != "model"}
    assert AcceptanceResult.from_json(legacy).model is None


def test_gate_status_vocabulary_enforced():
    with pytest.raises(ValueError):
        GateResult("x", "d", "t", "identity", "ok")


# ---- the tree -------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(MODELS))
def test_mock_run_of_every_model_is_green_and_on_budget(name):
    results = run_ladder((name, name), accepted_by="test sign-off")
    top = results[-1]
    assert top.verdict == "green", [g for g in top.gates if g.status != "pass"]
    ran = [g for g in top.gates if g.status != "not_run" and "from" not in g.evidence]
    # duration: the mock clock is exactly the budgets of the gates that ran in this tree
    assert top.duration_s == pytest.approx(sum(g.budget_s for g in ran))
    assert top.budget_s == pytest.approx(sum(p.gate.budget_s for p in tree_gates(default_node(name, name))))


def _injection_cases():
    for name in sorted(MODELS):
        for item in tree_gates(default_node(name, name)):
            yield name, item.id, item.gate.stage


CASES = list(_injection_cases())


def test_fault_injection_catches_every_gate_mutation_score_100():
    """Inject each gate's fault (mock): that gate fails, the verdict is red, every later stage is not_run; and the next
    clean run is green again (steady state restored: nothing of the fault sticks)."""
    caught = 0
    missed = []
    prepared = set()
    for name, gate_id, stage in CASES:
        if name not in prepared:  # the children's stored results, bottom-up, once per model
            for child in list(walk(default_node(name, name)))[:0:-1]:
                run_acceptance_test(child)
            prepared.add(name)
        result = run_acceptance_test((name, name), inject=[gate_id], save=False)
        again = run_acceptance_test((name, name), save=False, accepted_by="test sign-off")
        later = [g for g in result.gates
                 if G.STAGES.index(g.stage) > G.STAGES.index(stage) and "from" not in g.evidence
                 and not g.evidence.get("reason", "").startswith("isolated")]
        ok = (result.gate(gate_id).status == "fail" and result.verdict == "red"
              and all(g.status == "not_run" for g in later) and again.verdict == "green")
        caught += ok
        if not ok:
            missed.append((name, gate_id))
    score = 100.0 * caught / len(CASES)
    print(f"\nacceptance mutation score: {caught}/{len(CASES)} injected faults caught = {score:.1f} %")
    assert missed == [] and score == 100.0


def test_preflight_failure_fails_the_first_bringup_gate():
    from robot_skills.tasks.acceptance import run as run_module

    repo = run_module._robot_bt_repo()
    # a robot_bt repo view whose PreflightCheck fails (not homed, and no Home to fix it)
    import xml.etree.ElementTree as ET
    from robot_bt.repo import Repo as BtRepo, Subtree

    failing = ET.fromstring('<Sequence name="PreflightCheck"><Inverter><IsFaulted/></Inverter><IsHomed/></Sequence>')
    view = BtRepo(root=repo.root, leaves=repo.leaves,
                  subtrees={**repo.subtrees, "PreflightCheck": Subtree("PreflightCheck", "test", failing)})
    original = dict(READY)
    READY["homed"] = False
    try:
        result = run_acceptance_test(("p", "pendulum"), repo=view, save=False)
    finally:
        READY.clear()
        READY.update(original)
    first = [g for g in result.gates if g.stage == "bringup"][0]
    assert first.status == "fail" and first.evidence["reason"] == "PreflightCheck failed"
    assert result.verdict == "red"
    assert all(g.status == "not_run" for g in result.gates
               if G.STAGES.index(g.stage) > G.STAGES.index("bringup") and "from" not in g.evidence)


def test_committed_xml_equals_generator():
    repo = Path(robot_bt.__file__).resolve().parents[2]
    folder = repo / "subtrees" / "acceptance"
    if not folder.is_dir():
        pytest.skip("robot_bt checkout without subtrees/acceptance")
    generated = all_model_xml()
    committed = {p.name: p.read_text() for p in folder.glob("*.xml")}
    assert committed == generated, "regenerate: python -m robot_skills.tasks.acceptance tree --model <m> --out ..."


# ---- resolving a deployment and real mode ----------------------------------------------------------------------------
def test_resolve_forms():
    assert resolve("north_shore_transfer_station") is NORTH_SHORE
    assert resolve(("pendulum_can11", "pendulum")).model == "pendulum"
    assert resolve(("x", "staircase_cell")).model == "staircase_cell"
    pilot = resolve("bam_fb_pilot_nov_28_2026")  # Deployment DB lists its slots: the children are those
    assert pilot.model == "pick_cell" and {c.slot for c in pilot.children} == {"arm", "fivebar"}

    class Record:
        id, rung = "can16-bench-rotor", "servo"

    assert resolve(Record()).model == "servo"

    class Overlay:
        rung = "arm"

    assert resolve(("bam-fb-arm", Overlay())).model == "arm"
    with pytest.raises(ValueError):
        resolve(("x", "staircase_cell"), rung="arm")


class Driver:
    """A robot with the robot_bt bring-up interface; run_gate answers pass for everything it is asked."""

    def __init__(self, with_run_gate=True):
        self.asked = []
        if with_run_gate:
            self.run_gate = self._run_gate

    def home(self):
        return True

    def calibrate(self):
        return True

    def execute_joint_trajectory(self, name, time_factor):
        return {"ok": True}

    def _run_gate(self, gate_id):
        self.asked.append(gate_id)
        return {"status": "pass", "evidence": {"measured": 1.0}}


def test_real_mode_never_passes_what_nothing_checks(tmp_path, monkeypatch):
    import robot_bt.preflight as preflight

    monkeypatch.setattr(preflight, "STATE_ROOT", tmp_path / "bt")
    driver = Driver()
    result = run_acceptance_test(("s", "servo"), robot=driver, save=False)
    assert result.mode == "real"
    assert result.gate("S1").status == "pass" and result.gate("S1").evidence == {"measured": 1.0}
    assert result.gate("S2").status == "not_run"  # no check exists: never a pass, even when the driver says pass
    assert result.verdict == "amber" and driver.asked == ["S1"]
    bare = run_acceptance_test(("s", "servo"), robot=Driver(with_run_gate=False), save=False)
    assert {g.status for g in bare.gates} == {"not_run"} and bare.verdict == "amber"


# ---- prior-art additions: safety stage, scope, freshness, measurements, ordering, sign-off -----------------------------
def test_safety_stage_holds_the_human_stops_from_arm_up():
    assert G.STAGES.index("lifecycle") < G.STAGES.index("safety") < G.STAGES.index("wear_in")
    for gid in ("ST5", "C6", "B3", "L7", "F2", "A12"):
        gate = next(g for g in G.ALL if g.id == gid)
        assert gate.stage == "safety" and gate.witness == "human"
    for name in ("arm", "station", "cell", "line", "facility"):
        assert any(p.gate.stage == "safety" for p in plan(default_node(name, name))), name
    assert not any(g.stage == "safety" for g in G.SERVO + G.PENDULUM)


def test_scope_triggers_and_cited_numbers():
    by_id = {(g.model, g.id): g for g in G.ALL}
    assert by_id[("servo", "S7")].scope == "qualification" and by_id[("servo", "S1")].scope == "acceptance"
    assert all(set(g.rerun_after) <= set(G.TRIGGERS) for g in G.ALL)
    assert "30 cycles" in by_id[("arm", "A4")].target and by_id[("arm", "A4")].provenance == "standard"
    assert "30-day" in by_id[("facility", "F1")].target and "5-day" in by_id[("facility", "F5")].target
    assert by_id[("cell", "C9")].budget_s >= 10 * 3600
    assert "95 %" in by_id[("line", "L5")].target and by_id[("line", "L5")].provenance == "proposed"
    assert "commissioning_agent" in by_id[("pendulum", "P2")].check and "Warm Up" in by_id[("pendulum", "P10")].check


def test_gates_within_a_stage_run_most_likely_to_fail_per_second_first():
    for name in MODELS:
        items = tree_gates(default_node(name, name))
        for stage in G.STAGES:
            ratios = [p.gate.p_fail / p.gate.budget_s for p in items if p.gate.stage == stage]
            assert ratios == sorted(ratios, reverse=True), (name, stage)


def test_an_old_stored_pass_is_stale_and_amber(results_root):
    run_acceptance_test(("p/servo", "servo"))
    path = results_root / "p/servo/latest.json"
    data = json.loads(path.read_text())
    data["stamp"] = "2020-01-01T00-00-00.000000Z"
    path.write_text(json.dumps(data))
    parent = run_acceptance_test(("p", "pendulum"))
    s6 = parent.gate("servo.S6")  # performance: valid 90 days
    assert s6.status == "pass" and s6.stale and parent.verdict == "amber"
    assert json.loads((results_root / "p/latest.json").read_text())["gates"][
        [g.id for g in parent.gates].index("servo.S6")]["stale"] is True


def test_first_install_needs_a_sign_off():
    run_acceptance_test(("q/servo", "servo"))
    assert run_acceptance_test(("q", "pendulum"), first_install=True).verdict == "amber"
    signed = run_acceptance_test(("q", "pendulum"), first_install=True, accepted_by="Zach")
    assert signed.verdict == "green" and signed.to_json()["accepted_by"] == "Zach"


def test_real_mode_carries_measurements_and_the_unit(tmp_path, monkeypatch):
    import robot_bt.preflight as preflight

    monkeypatch.setattr(preflight, "STATE_ROOT", tmp_path / "bt")

    class Measuring(Driver):
        def _run_gate(self, gate_id):
            return {"status": "pass", "evidence": {}, "measurements": [
                {"name": "sigma", "value": 1.2, "unit": "mrad", "low": None, "high": 3.6, "outcome": "pass"}]}

        def unit(self):
            return {"firmware": "0x0108", "serial": "e68d08fb"}

    result = run_acceptance_test(("s", "servo"), robot=Measuring(), save=False)
    data = result.to_json()
    s1 = data["gates"][[g["id"] for g in data["gates"]].index("S1")]
    assert s1["measurements"][0]["value"] == 1.2 and s1["measurements"][0]["high"] == 3.6
    assert data["unit"] == {"firmware": "0x0108", "config_hash": None, "station": None, "serial": "e68d08fb"}
    assert AcceptanceResult.from_json(data).to_json() == data


# ---- Linked deployments: slots, the unit in a slot, evidence that follows the serial -----------------------------------
from robot_skills.tasks.acceptance import links  # noqa: E402

UNIT = "moteus:e68d08fb"


def _installs(tmp_path, *rows):
    (tmp_path / "installs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def _row(**extra):
    return {"unit": UNIT, "parent": "one-dof-test-rack", "slot": "shoulder_pendulum", "deployment": "pendulum_can11",
            "installed_at": "2026-11-15T00:00:00Z", **extra}


needs_links = pytest.mark.skipif(not links.links_path().is_file(), reason="Deployment DB's links.py is not here")


def test_survives_install_defaults_to_the_placement():
    by_id = {(g.model, g.id): g for g in G.ALL}
    assert by_id[("servo", "S7")].survives_install is True  # isolated: intrinsic to the unit
    assert by_id[("servo", "S1")].survives_install is False  # in place: depends on the mount
    assert by_id[("pendulum", "P6")].survives_install is False  # isolated, but measured on its station


@needs_links
def test_bench_then_rack_carries_the_units_isolated_gates_with_stamp_and_serial(tmp_path):
    _installs(tmp_path, _row())
    bench = run_ladder("pendulum_can11", rung="pendulum")[-1]  # the bench: a temporary deployment of the unit
    assert bench.to_json()["unit"]["serial"] == UNIT
    rack = run_acceptance_test("one-dof-test-rack")
    assert rack.model == "pendulum_rack"
    s7 = rack.gate("shoulder_pendulum.servo.S7")
    assert s7.status == "pass" and not s7.stale
    assert s7.evidence["serial"] == UNIT and s7.evidence["from"] == "pendulum_can11"
    assert s7.evidence["from_stamp"] == bench.stamp and s7.evidence["installed_at"] == "2026-11-15T00:00:00Z"
    empty = rack.gate("wrist_pendulum.P1")  # an empty slot runs nothing and passes nothing
    assert empty.status == "not_run" and "empty" in empty.evidence["reason"]
    assert rack.verdict == "amber" and "not run" in rack.to_json()["verdict_reason"]


@needs_links
def test_a_swapped_unit_reads_not_run_never_its_predecessors_green(tmp_path):
    _installs(tmp_path, _row())
    run_ladder("pendulum_can11", rung="pendulum")
    _installs(tmp_path, _row(), _row(removed_at="2026-12-01T00:00:00Z"),
              _row(unit="moteus:a1b2c3d4", deployment=None, installed_at="2026-12-01T00:00:00Z"))
    rack = run_acceptance_test("one-dof-test-rack")
    s7 = rack.gate("shoulder_pendulum.servo.S7")
    assert s7.status == "not_run" and "moteus:a1b2c3d4" in s7.evidence["reason"]


@needs_links
def test_installed_after_the_bench_only_install_proof_gates_carry(tmp_path):
    _installs(tmp_path, _row(installed_at="2026-11-15T00:00:00Z"))
    run_ladder("pendulum_can11", rung="pendulum")
    _installs(tmp_path, _row(installed_at="2099-01-01T00:00:00Z"))  # moved into the slot after the bench run
    rack = run_acceptance_test("one-dof-test-rack")
    assert rack.gate("shoulder_pendulum.servo.S7").status == "pass" and not rack.gate("shoulder_pendulum.servo.S7").stale
    p6 = rack.gate("shoulder_pendulum.P6")  # twin fidelity on the station: does not survive an install
    assert p6.status == "pass" and p6.stale and "before this install" in p6.evidence["carried"]
