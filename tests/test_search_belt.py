"""Search the belt when nothing is in view (Zach, 2026-12-04): the SearchBelt subtree on a simulated belt, and the rig cell
against a stand-in belt-net. Device-free: nothing here opens a belt, a bus or a camera.

- the plan: offsets +100, -100, +200, -200, ... +500, -500 from the start (relative +100, -200, +300, ...);
- an item 250 mm upstream is found on the leg out to +200 (or seen mid-leg on the leg to +300 with a narrow view, the
  belt stopped short of the turnaround), one 150 mm downstream on the leg to -100, the belt stopped near it;
- an empty belt: FAILURE "belt searched +/-500 mm, nothing in view" after the whole pattern, travel bounded, the belt
  back at the start (or left at -500 with keep_position);
- the belt never goes past +/-cap from the start, a refused move ends the search, and the rig cell drives belt-net with
  one absolute goto per leg inside the cap.
"""

from __future__ import annotations

import json
import stat
import sys
from pathlib import Path

import pytest

pytest.importorskip("robot_bt", reason="robot_bt ticks the tree (robot_skills[bt])")

from robot_skills.skills.belt_search import BeltSearch, belt_search_offsets, relative_moves  # noqa: E402
from robot_skills.tasks.belt_search_cells import CommandLook, NetBelt, NetBeltCell, SimBeltCell  # noqa: E402
from robot_skills.tasks.search_belt import main, search_belt  # noqa: E402
from test_bt_subtree_scenarios import tree_folder  # noqa: E402, F401 - the pick trees' shared fixture

CAP = 500.0
TOL = 1e-6


def furthest(cell: SimBeltCell) -> float:
    start = cell.belt.trail[0]
    return max(abs(p - start) for p in cell.belt.trail)


# ---- the plan ------------------------------------------------------------------------------------------------------
def test_the_zigzag_grows_by_one_step_each_turn_out_to_the_cap():
    offsets = belt_search_offsets(100, 500)
    assert offsets == (100, -100, 200, -200, 300, -300, 400, -400, 500, -500)
    assert relative_moves(offsets) == (100, -200, 300, -400, 500, -600, 700, -800, 900, -1000)
    assert belt_search_offsets(150, 400) == (150, -150, 300, -300, 400, -400)  # a last turn at exactly the cap
    with pytest.raises(ValueError):
        belt_search_offsets(0, 500)
    with pytest.raises(ValueError):
        belt_search_offsets(100, 50)


def test_the_search_state_is_a_value():
    search = BeltSearch.plan(start_mm=1000.0)
    first = search.advanced()
    assert search.leg == 0 and first.leg == 1 and first.target_mm == 100
    read = first.read(1100.0).read(900.0)
    assert read.travelled_mm == 300 and read.furthest_mm == 100 and first.travelled_mm == 0
    last = search
    for _ in range(10):
        last = last.advanced()
    assert last.over and last.advanced() is None


# ---- the subtree on a simulated belt ---------------------------------------------------------------------------------
def test_an_item_250_mm_upstream_is_found_on_the_leg_out_to_plus_200_and_the_belt_stops_by_it():
    cell = SimBeltCell(items_mm=(250,))
    run = search_belt(cell)
    assert run.result == "SUCCESS" and run.found and run.why == ""
    assert run.search.leg == 3 and run.search.target_mm == 200  # +100, -100, then +200: in view from +190
    assert run.look.found and run.look.items[0]["offset_mm"] == 250
    assert abs(run.position_mm - 250) <= 60  # stopped with the item in view
    assert furthest(cell) <= 200 + TOL  # never ran past the leg that found it


def test_a_moving_look_stops_the_belt_mid_leg():
    """A narrow view (+/-30 mm): nothing at the +200 turnaround; the watch sees the item go by on the leg to +300 and
    the halt stops the belt short of that turnaround."""
    cell = SimBeltCell(items_mm=(250,), view_half_mm=30.0)
    run = search_belt(cell)
    assert run.found and run.search.leg == 5 and run.search.target_mm == 300
    assert cell.belt.stops >= 1 and run.position_mm < 300 - 5  # halted, not arrived
    assert abs(run.position_mm - 250) <= 30


def test_without_the_moving_look_only_turnarounds_are_looked_at():
    cell = SimBeltCell(items_mm=(250,), view_half_mm=30.0)
    run = search_belt(cell, look_while_moving=False)
    assert not run.found  # 250 is 50 mm from every turnaround: the rig's slow look needs a wider view or a finer step
    narrow = search_belt(SimBeltCell(items_mm=(250,), view_half_mm=30.0), look_while_moving=False, step_mm=50)
    assert narrow.found and abs(narrow.position_mm - 250) <= 30


def test_an_item_150_mm_downstream_is_found_on_the_first_backward_leg():
    cell = SimBeltCell(items_mm=(-150,))
    run = search_belt(cell)
    assert run.found and run.search.leg == 2 and run.search.target_mm == -100
    assert abs(run.position_mm + 150) <= 60
    assert furthest(cell) <= 100 + TOL


def test_an_item_already_in_view_moves_nothing():
    cell = SimBeltCell(items_mm=(20,))
    run = search_belt(cell)
    assert run.found and run.search.leg == 0 and cell.belt.moves == []


def test_an_empty_belt_fails_after_the_whole_pattern_and_returns_to_the_start():
    cell = SimBeltCell(items_mm=(), start_mm=1234.0)
    run = search_belt(cell)
    assert run.result == "FAILURE" and not run.found
    assert run.why.startswith("belt searched +/-500 mm, nothing in view")
    assert run.search.leg == 10 and run.search.over
    assert run.position_mm == pytest.approx(1234.0)  # back at the start
    assert run.why.endswith("belt left +0 mm from the start")
    # bounded: the ten legs (100+200+...+1000 = 5500 mm) and the 500 mm home, nothing more
    assert cell.belt.travelled_mm == pytest.approx(6000.0)
    assert [m for m, _ in cell.belt.moves] == pytest.approx([100, -200, 300, -400, 500, -600, 700, -800, 900, -1000, 500])
    assert all(speed == 20.0 for _, speed in cell.belt.moves)  # slow, one continuous move per leg
    assert furthest(cell) == pytest.approx(CAP)


def test_keep_position_leaves_the_belt_where_the_last_leg_ended():
    cell = SimBeltCell(items_mm=())
    run = search_belt(cell, keep_position=True)
    assert not run.found and run.position_mm == pytest.approx(-500.0)
    assert "belt left -500 mm from the start" in run.why


@pytest.mark.parametrize("items,step,cap", [((), 100, 500), ((), 150, 400), ((), 100, 300), ((700,), 100, 500),
                                            ((-650,), 100, 500), ((250,), 100, 500)])
def test_the_belt_never_goes_past_the_cap(items, step, cap):
    cell = SimBeltCell(items_mm=items)
    run = search_belt(cell, step_mm=step, cap_mm=cap)
    assert furthest(cell) <= cap + TOL
    if abs(items[0] if items else 1e9) > cap + 60:
        assert not run.found and run.why.startswith(f"belt searched +/-{cap:g} mm, nothing in view")


def test_a_refused_move_ends_the_search_and_says_where():
    cell = SimBeltCell(items_mm=(), refuse_after_moves=2)
    run = search_belt(cell)
    assert not run.found and run.why.startswith("belt search stopped at -100 mm from the start: refused: lease lost")
    assert len(cell.belt.moves) == 2  # no leg after the refusal, and the way home is refused too


def test_a_speed_over_the_belts_cap_is_refused_before_anything_moves():
    cell = SimBeltCell(items_mm=(250,))
    run = search_belt(cell, speed_mm_s=80.0)
    assert not run.found and "over cap" in run.why and cell.belt.moves == []


def test_the_cli_prints_the_result_and_exits_on_it(capsys, monkeypatch):
    monkeypatch.setenv("SIM_ITEMS_MM", "-150")
    assert main(["--cell", "robot_skills.tasks.belt_search_cells:sim_belt_cell"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["found"] and doc["legs"] == 2 and abs(doc["offset_mm"] + 150) <= 60
    monkeypatch.setenv("SIM_ITEMS_MM", "")
    assert main(["--cell", "robot_skills.tasks.belt_search_cells:sim_belt_cell", "--cap-mm", "200"]) == 1
    assert json.loads(capsys.readouterr().out)["why"].startswith("belt searched +/-200 mm, nothing in view")


# ---- the rig cell against a stand-in belt-net (no device) -----------------------------------------------------------
FAKE_BELT_NET = r'''#!{python}
import json, sys
from pathlib import Path
state = Path({state!r}); log = Path({log!r})
doc = json.loads(state.read_text()) if state.exists() else {{"position_mm": {start}}}
args = sys.argv[1:]
with log.open("a") as f:
    f.write(json.dumps(args) + "\n")
if args[0] == "status":
    print(json.dumps({{"position_mm": doc["position_mm"]}}))
elif args[0] == "goto":
    doc["position_mm"] = float(args[1])
state.write_text(json.dumps(doc))
'''

FAKE_LOOK = r'''#!{python}
import json
from pathlib import Path
pos = json.loads(Path({state!r}).read_text())["position_mm"]
item = {item}
seen = item is not None and abs(pos - item) <= 60
print("belt_look: loading\n" + json.dumps({{"targets": [{{"item": "vial", "graspable": seen, "refusals": []}}]}}))
'''


def _script(path: Path, text: str) -> str:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


@pytest.mark.parametrize("item", [250.0, None])
def test_the_rig_cell_drives_belt_net_with_one_goto_per_leg_inside_the_cap(tmp_path, item):
    start = 4000.0
    state, log = tmp_path / "belt.json", tmp_path / "calls.jsonl"
    belt_net = _script(tmp_path / "belt-net", FAKE_BELT_NET.format(python=sys.executable, state=str(state),
                                                                   log=str(log), start=start))
    look = _script(tmp_path / "look", FAKE_LOOK.format(python=sys.executable, state=str(state),
                                                       item=None if item is None else start + item))
    cell = NetBeltCell(belt=NetBelt(belt_net, holder="test-search"), look=CommandLook(look))
    run = search_belt(cell, look_while_moving=False)
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    verbs = [c[0] for c in calls]
    assert verbs[0] == "acquire" and verbs[-2:] == ["hold-still", "release"]
    assert all("--holder" in c and c[c.index("--holder") + 1] == "test-search" for c in calls if c[0] != "status")
    gotos = [float(c[1]) - start for c in calls if c[0] == "goto"]
    assert gotos and all(abs(g) <= CAP + TOL for g in gotos)
    if item is None:
        assert not run.found and run.why.startswith("belt searched +/-500 mm, nothing in view")
        assert gotos == pytest.approx([100, -100, 200, -200, 300, -300, 400, -400, 500, -500, 0])
    else:
        assert run.found and gotos == pytest.approx([100, -100, 200]) and run.position_mm == start + 200
        assert run.look.detail == "1 graspable of 1 targets"


def test_the_rig_cell_reads_a_definite_refusal(tmp_path):
    belt_net = _script(tmp_path / "belt-net", f"#!{sys.executable}\nimport sys, json\n"
                       "a = sys.argv[1:]\n"
                       "print(json.dumps({'position_mm': 0.0})) if a[0] == 'status' else None\n"
                       "sys.exit(2 if a[0] == 'goto' else 0)\n")
    look = _script(tmp_path / "look", f"#!{sys.executable}\nprint('{{\"targets\": []}}')\n")
    run = search_belt(NetBeltCell(belt=NetBelt(belt_net), look=CommandLook(look)), look_while_moving=False)
    assert not run.found and "refused: belt-net rc 2" in run.why


# ---- inside the pick tree: GetGrasp searches the belt after empty looks ------------------------------------------------
class _ClockedBelt:
    """A SimBelt that moves on the scripted pick cell's clock (the scenario's owner loop never calls wait_s)."""

    def __init__(self, clock) -> None:
        from robot_skills.tasks.belt_search_cells import SimBelt

        self.clock, self.belt, self.last = clock, SimBelt(0.0), clock.now

    def _catch_up(self) -> None:
        now = self.clock.now
        if now > self.last:
            self.belt.advance(now - self.last)
            self.last = now

    def position_mm(self):
        self._catch_up()
        return self.belt.position_mm()

    def start(self, delta_mm, speed_mm_s):
        self._catch_up()
        self.belt.start(delta_mm, speed_mm_s)

    def status(self):
        self._catch_up()
        return self.belt.status()

    def stop(self):
        self._catch_up()
        self.belt.stop()


def _get_grasp_with_a_belt(tree_folder, items_mm, after_looks):
    from dataclasses import replace

    from robot_skills.tasks.belt_search_cells import SimLook
    from test_bt_subtree_scenarios import Run

    board = {"start_at": "never"}
    if after_looks is not None:
        board.update(belt_search_after_looks=after_looks, belt_search_look_while_moving=False)
    run = Run(tree_folder, {"tree": "GetGraspHarness", "ticks": 60_000, "blackboard": board, "world": {"tray": []},
                            "given": {"arm": {"on": "ready", "clock_s": "end"}}})
    belt = _ClockedBelt(run.clock)
    shim = type("Shim", (), {"now": property(lambda self: run.clock.now), "belt": belt.belt})()
    look = SimLook(shim, items_mm, view_half_mm=60.0, look_s=0.5)
    run.sim.robot = replace(run.wiring, belt=belt, look=look)
    return run.go(), belt.belt, look


def test_get_grasp_searches_the_belt_after_empty_looks_and_stops_by_the_item(tree_folder):
    run, belt, _ = _get_grasp_with_a_belt(tree_folder, (250.0,), after_looks=1)
    assert run.board["empty_looks"] >= 1 and belt.moves  # the empty tray's look counted, then the belt was searched
    assert [m for m, _ in belt.moves] == pytest.approx([100, -200, 300])  # found on the leg out to +200
    assert abs(belt.position - 250.0) <= 60.0 and belt.state == "done"


def test_get_grasp_on_an_empty_belt_searches_the_whole_pattern_and_comes_home(tree_folder):
    _, belt, _ = _get_grasp_with_a_belt(tree_folder, (), after_looks=1)
    assert [m for m, _ in belt.moves][:11] == pytest.approx([100, -200, 300, -400, 500, -600, 700, -800, 900, -1000, 500])
    assert max(abs(p) for p in belt.trail) <= CAP + TOL


def test_get_grasp_never_touches_the_belt_unless_the_cell_sets_it(tree_folder):
    _, belt, look = _get_grasp_with_a_belt(tree_folder, (250.0,), after_looks=None)
    assert belt.moves == [] and look.frames == []
