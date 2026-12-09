"""search_belt on the one engine (robot_bt_agent/feedback/2026-12-02-the-tree-engine-is-not-ours-to-hand-roll.md):
the task ticks SearchBelt on the engine robot_bt's `engine_of(None)` names, stock BehaviorTree.CPP unless
$ROBOT_BT_ENGINE says otherwise, and answers exactly what robot_bt's hand-written engine answers on the same belt.

"The same" here: the result, the why, the search as it ended, the look, where the belt stands, every move the belt
made, and the trace rows, modulo the one documented trace difference with a robot (cpp/CONFORMANCE.md D1: robot_bt's
engine writes an action's RUNNING row before it calls the leaf, so an action that answers at once has a RUNNING row
there and none on stock). Device-free: a simulated belt only.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("robot_bt", reason="robot_bt ticks the tree (robot_skills[bt])")

from robot_skills.tasks.belt_search_cells import SimBeltCell  # noqa: E402
from robot_skills.tasks.search_belt import main, search_belt  # noqa: E402

ENGINE_VARIABLE = "ROBOT_BT_ENGINE"


def without_d1(rows) -> list[tuple]:
    """The trace as both engines write it: each row's tick, time, path and status, robot_bt's engine's RUNNING row of
    an action that completed in the same tick left out (CONFORMANCE.md D1)."""
    rows = [row for row in rows if row.get("type") == "tick"]
    kept = []
    for index, row in enumerate(rows):
        if row.get("kind") == "action" and row["status"] == "RUNNING":
            later = [r for r in rows[index + 1:] if r["path"] == row["path"] and r["tick"] == row["tick"]]
            if later and later[0]["status"] in ("SUCCESS", "FAILURE"):
                continue
        kept.append((row["tick"], row["t_s"], row["path"], row["status"]))
    return kept


def observed(run, cell) -> dict:
    return {"result": run.result, "why": run.why, "search": run.search, "look": run.look, "position_mm": run.position_mm,
            "last_error": run.last_error, "moves": list(cell.belt.moves), "trail": list(cell.belt.trail),
            "rows": without_d1(run.rows)}


def test_the_default_engine_is_robot_bts_default_stock_behaviortree_cpp(monkeypatch):
    monkeypatch.delenv(ENGINE_VARIABLE, raising=False)
    run = search_belt(SimBeltCell(items_mm=(250,)))
    assert run.engine == "cpp" and run.found
    monkeypatch.setenv(ENGINE_VARIABLE, "python")
    assert search_belt(SimBeltCell(items_mm=(250,))).engine == "python"


CASES = [dict(items_mm=(250,)), dict(items_mm=(250,), view_half_mm=30.0), dict(items_mm=(-150,)), dict(items_mm=(20,)),
         dict(items_mm=(), start_mm=1234.0), dict(items_mm=(), refuse_after_moves=2), dict(items_mm=(700,))]
SETTINGS = [{}, {"keep_position": True}, {"look_while_moving": False, "step_mm": 50}, {"speed_mm_s": 80.0},
            {"step_mm": 150, "cap_mm": 400}]


@pytest.mark.parametrize("settings", SETTINGS, ids=lambda s: ",".join(s) or "defaults")
@pytest.mark.parametrize("belt", CASES, ids=lambda c: ",".join(f"{k}={v}" for k, v in c.items()))
def test_stock_answers_what_the_hand_written_engine_answers(belt, settings):
    seen = {}
    for engine in ("python", "cpp"):
        cell = SimBeltCell(**belt)
        run = search_belt(cell, engine=engine, **settings)
        assert run.engine == engine
        seen[engine] = observed(run, cell)
    assert seen["python"]["rows"], "the trace is not empty"
    assert seen["cpp"] == seen["python"]


def test_the_cli_takes_the_engine_and_says_which_ran(capsys, monkeypatch):
    monkeypatch.setenv("SIM_ITEMS_MM", "-150")
    for engine in ("python", "cpp"):
        assert main(["--cell", "robot_skills.tasks.belt_search_cells:sim_belt_cell", "--engine", engine]) == 0
        doc = json.loads(capsys.readouterr().out)
        assert doc["engine"] == engine and doc["found"] and doc["legs"] == 2


def test_a_trace_file_is_written_on_stock(tmp_path, monkeypatch):
    monkeypatch.delenv(ENGINE_VARIABLE, raising=False)
    path = tmp_path / "search.jsonl"
    run = search_belt(SimBeltCell(items_mm=(-150,)), trace=path)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert run.engine == "cpp" and len(rows) == len(run.rows) and rows[0]["path"] == run.rows[0]["path"]
