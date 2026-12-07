"""The setup-routines sim orchestration (examples/setup_routines_sim.py): seeds in, one truth table and one exit code out.

What it must do (the setup-routines-sim lane, 2026-12-06; Zach's Daily Note Dec 3: "I kinda feel Like I want to see each of
these routines in simulation" - joint homing, conveyor belt probing, hand-eye calibration, background image capture):
  - run PowerOn's cold plug-in (all four routines) once per seed, each seed a different HIDDEN cell, through a runner it is
    handed (the real one spawns examples/power_on_sim.sh; these tests hand it a fake);
  - read each seed's summary.json into rows of hidden truth vs recovered value, each gated by a threshold that already lives
    somewhere (the gate names its source) - never one made up here;
  - exit 0 only when every routine ran and passed on every seed; a routine that did not run is a failure, not a skip;
  - write <out>/truth_table.json and <out>/truth_table.md, and keep each seed's deployment-style result set apart from its
    truth (<out>/seed_<n>/deployment/... vs <out>/seed_<n>/truth/...).
These tests need only the standard library: the orchestration itself must stay importable without the sim stack.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))
import setup_routines_sim as S  # noqa: E402

ROUTINES = ("homing", "conveyor_probing", "hand_eye", "background")


def _matrix(x, y, z):
    return [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, y], [0.0, 0.0, 1.0, z], [0.0, 0.0, 0.0, 1.0]]


def cold_summary(seed: int) -> dict:
    """A summary.json as examples/power_on_sim.py writes it for `--only cold` (the fields the orchestration reads)."""
    ran = ["home", "hand_eye", "belt_touches", "background", "conveyor_touch", "conveyor_fit"]
    proof = {
        "homing": {"outcome": "homed", "zero_error_deg": {"J1": 0.0001, "J2": -0.004, "C1": -0.008, "W1": 0.002, "W2": 0.002,
                                                           "W3": -0.002, "CLAW": 0.00004},
                   "worst_deg": 0.008, "gate_deg": 0.1, "passed": True,
                   "fivebar_hidden_offset_deg": {"J1": 17.8, "J2": -97.4, "C1": 149.0}},
        "hand_eye": {"passed_own_gates": True, "reasons": [], "camera_position_error_mm": 0.9, "camera_rotation_error_deg": 0.11,
                     "pick_error_at_belt_mm": {"worst": 0.62, "rms": 0.4, "places": 48}, "gate_mm": 1.0, "passed": True,
                     "camera_true": _matrix(-0.30, 0.01, 0.95), "camera_fit": _matrix(-0.3009, 0.01, 0.95)},
        "background": {"version": 1, "coverage": 0.991, "median_error_mm": 1.09, "p95_abs_error_mm": 3.38, "passed": True,
                       "min_coverage": 0.95, "tolerance_mm": 6.0},
        "conveyor": {"table": [
            {"quantity": "belt height at the reference", "unit": "mm", "truth": 3.48, "recovered": 3.41, "error": -0.07},
            {"quantity": "belt tilt across (left up)", "unit": "deg", "truth": 0.492, "recovered": 0.497, "error": 0.005},
            {"quantity": "belt tilt along", "unit": "deg", "truth": 0.061, "recovered": 0.049, "error": -0.012},
            {"quantity": "crown", "unit": "mm", "truth": 1.13, "recovered": 1.03, "error": -0.099}],
            "over_limit": {}, "passed": True},
    }
    row = {"scenario": "cold", "result": "SUCCESS", "ran": ran, "expected": ran, "plan_runs": ran, "agrees": True, "proof": proof}
    return {"seed": seed, "hidden": {"seed": seed}, "scenarios": [row]}


def fake_runner(summaries: dict):
    calls = []

    def run(seed: int, seed_out: Path, fivebar_offsets_deg: dict) -> Path:
        calls.append((seed, seed_out, dict(fivebar_offsets_deg)))
        (seed_out / "deployment" / "bam_fb_v2").mkdir(parents=True, exist_ok=True)
        (seed_out / "truth").mkdir(parents=True, exist_ok=True)
        path = seed_out / "summary.json"
        path.write_text(json.dumps(summaries[seed]))
        return path

    run.calls = calls
    return run


# ---------------------------------------------------------------------------------------------------------------- the gates

def test_every_routine_has_a_gate_with_a_named_source():
    assert set(S.GATES) == set(ROUTINES)
    for routine, gates in S.GATES.items():
        assert gates, routine
        for gate in gates:
            assert gate.limit > 0 and gate.unit and gate.source.strip(), (routine, gate)


def test_the_gates_are_the_existing_thresholds():
    by = {(r, g.quantity): g for r, gates in S.GATES.items() for g in gates}
    assert by[("homing", "worst |zero error|")].limit == 0.1          # sim2real routine_ruler.GATE_DEG
    assert "GATE_DEG" in by[("homing", "worst |zero error|")].source
    assert by[("conveyor_probing", "belt height at the reference")].limit == 0.3     # test_calibrate_conveyor_sim LIMITS
    assert by[("conveyor_probing", "belt tilt across (left up)")].limit == 0.05
    assert by[("conveyor_probing", "belt tilt along")].limit == 0.05
    assert by[("hand_eye", "camera position")].limit == 5.0           # Zach 12-04, memory feedback-hand-eye-5mm-ok
    assert "feedback-hand-eye-5mm-ok" in by[("hand_eye", "camera position")].source
    assert by[("background", "p95 |depth - true depth|")].limit == 6.0   # bam_belt_background BuilderConfig.belt_tol_m
    assert by[("background", "coverage shortfall")].limit == pytest.approx(0.05)  # BuilderConfig.min_coverage 0.95


def test_the_homing_gate_matches_sim2real_when_it_imports():
    ruler = pytest.importorskip("sim2real.sim.homing.routine_ruler")
    assert S.GATES["homing"][0].limit == ruler.GATE_DEG


# ---------------------------------------------------------------------------------------------------------------- the seeds

def test_each_seed_draws_its_own_hidden_fivebar_offsets():
    draws = {seed: S.draw_fivebar_offsets_deg(seed) for seed in (7, 11, 23)}
    assert all(set(d) == {"J1", "J2", "C1"} for d in draws.values())
    assert draws[7] == S.draw_fivebar_offsets_deg(7)                   # deterministic
    values = {tuple(sorted(d.items())) for d in draws.values()}
    assert len(values) == 3                                           # different per seed
    assert all(-180.0 < v < 180.0 for d in draws.values() for v in d.values())


# ---------------------------------------------------------------------------------------------------------------- the rows

def test_rows_hold_hidden_recovered_error_and_gate():
    rows = S.rows_from_summary(7, cold_summary(7))
    assert {r["routine"] for r in rows} == set(ROUTINES)
    for r in rows:
        assert set(r) >= {"seed", "routine", "quantity", "unit", "hidden", "recovered", "error", "limit", "source", "passed"}
    height = next(r for r in rows if r["quantity"] == "belt height at the reference")
    assert (height["hidden"], height["recovered"], height["error"], height["passed"]) == (3.48, 3.41, -0.07, True)
    camera = next(r for r in rows if r["quantity"] == "camera position")
    assert camera["error"] == pytest.approx(0.9, abs=1e-6) and camera["passed"]
    assert camera["hidden"] == pytest.approx([-300.0, 10.0, 950.0])   # mm: the hidden camera's position
    rotation = next(r for r in rows if r["quantity"] == "camera rotation")
    assert rotation["unit"] == "deg" and rotation["limit"] is None      # reported, never gated by a number made up here
    worst = next(r for r in rows if r["quantity"] == "worst |zero error|")
    assert worst["error"] == pytest.approx(0.008) and worst["unit"] == "deg" and worst["passed"]
    j2 = next(r for r in rows if r["routine"] == "homing" and r["quantity"] == "J2 zero")
    assert j2["hidden"] == -97.4 and j2["error"] == -0.004


def test_all_green_on_three_seeds_exits_zero_and_writes_the_table(tmp_path):
    seeds = (7, 11, 23)
    runner = fake_runner({s: cold_summary(s) for s in seeds})
    assert S.run(seeds, tmp_path, runner) == 0
    assert [c[0] for c in runner.calls] == list(seeds)
    assert all(c[1] == tmp_path / f"seed_{c[0]}" for c in runner.calls)
    assert all(c[2] == S.draw_fivebar_offsets_deg(c[0]) for c in runner.calls)
    table = json.loads((tmp_path / "truth_table.json").read_text())
    assert table["passed"] is True
    verdicts = {(v["seed"], v["routine"]): v["passed"] for v in table["verdicts"]}
    assert verdicts == {(s, r): True for s in seeds for r in ROUTINES}
    assert table["not_runnable"] == [dict(g) for g in S.NOT_RUNNABLE]
    md = (tmp_path / "truth_table.md").read_text()
    for routine in ROUTINES:
        assert routine in md
    for gate in (g for gates in S.GATES.values() for g in gates):
        assert gate.source in md


def test_one_failed_routine_fails_the_run(tmp_path):
    summaries = {s: cold_summary(s) for s in (7, 11, 23)}
    bad = summaries[11]["scenarios"][0]["proof"]["conveyor"]["table"][0]
    bad["recovered"], bad["error"] = 4.0, 0.52                         # height off by 0.52 mm > 0.3
    assert S.run((7, 11, 23), tmp_path, fake_runner(summaries)) == 1
    table = json.loads((tmp_path / "truth_table.json").read_text())
    failed = [(v["seed"], v["routine"]) for v in table["verdicts"] if not v["passed"]]
    assert failed == [(11, "conveyor_probing")]


def test_a_routine_that_did_not_run_is_a_failure_not_a_skip(tmp_path):
    summaries = {s: cold_summary(s) for s in (7, 11, 23)}
    row = summaries[23]["scenarios"][0]
    row["ran"] = [r for r in row["ran"] if r != "background"]
    del row["proof"]["background"]
    assert S.run((7, 11, 23), tmp_path, fake_runner(summaries)) == 1
    table = json.loads((tmp_path / "truth_table.json").read_text())
    verdict = next(v for v in table["verdicts"] if (v["seed"], v["routine"]) == (23, "background"))
    assert verdict["passed"] is False and "did not run" in verdict["why"]


def test_the_routines_own_gates_count_too(tmp_path):
    summaries = {s: cold_summary(s) for s in (7, 11, 23)}
    summaries[7]["scenarios"][0]["proof"]["hand_eye"]["passed_own_gates"] = False   # the subtree refused its own fit
    assert S.run((7, 11, 23), tmp_path, fake_runner(summaries)) == 1


def test_a_tree_that_disagrees_with_the_plan_fails(tmp_path):
    summaries = {s: cold_summary(s) for s in (7, 11, 23)}
    summaries[7]["scenarios"][0]["agrees"] = False
    summaries[7]["scenarios"][0]["result"] = "FAILURE"
    assert S.run((7, 11, 23), tmp_path, fake_runner(summaries)) == 1


def test_fewer_than_three_distinct_seeds_is_refused(tmp_path):
    with pytest.raises(ValueError):
        S.run((7, 7, 11), tmp_path, fake_runner({7: cold_summary(7), 11: cold_summary(11)}))


def test_the_not_runnable_list_names_the_missing_piece_and_the_fix():
    assert S.NOT_RUNNABLE
    for gap in S.NOT_RUNNABLE:
        assert set(gap) == {"what", "missing", "smallest_fix"} and all(str(v).strip() for v in gap.values())


def test_the_run_notes_reach_the_table(tmp_path):
    seeds = (7, 11, 23)
    assert S.run(seeds, tmp_path, fake_runner({s: cold_summary(s) for s in seeds}), {"homing_start": "calibration"}) == 0
    table = json.loads((tmp_path / "truth_table.json").read_text())
    assert table["notes"] == {"homing_start": "calibration"}
    assert "calibration" in (tmp_path / "truth_table.md").read_text()
