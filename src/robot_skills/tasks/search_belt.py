"""Search the belt when nothing is in view, in one call: tick the SearchBelt subtree on a cell, get the find or why not.

    run = search_belt(cell)                        # +100, -100, +200, ... out to +/-500 mm from where the belt stands
    run.result                                     # SUCCESS: an item in view, the belt stopped there; FAILURE: none
    run.look                                       # the look that found it (ItemsInView), or the last look
    run.why                                        # "belt searched +/-500 mm, nothing in view; belt left +0 mm ..."

    python -m robot_skills.tasks.search_belt --cell robot_skills.tasks.belt_search_cells:net_belt_cell \
        [--step-mm 100] [--cap-mm 500] [--speed-mm-s 20] [--no-watch] [--keep-position] [--json OUT] [--engine cpp|python]

Exit 0: an item in view; 1: the search found nothing (or the belt refused); 2: the search could not start.

WHY a task and a subtree (Zach, 2026-12-04: "if there's no items in view, it should run the conveyor belt ... check both
sides"): the pick trees call SearchBelt where a look found nothing (GetGrasp, after `belt_search_after_looks` empty
looks), and today's arm loop (lift_drop_session.sh, bash) calls this CLI at the same seam: one description, two callers.
The reading of his numbers and the WHYs are in skills/belt_search.py. The tree is the BehaviorTree.CPP v4 XML in
skills/trees/SearchBelt.xml; the engine is the one robot_bt's `engine_of(None)` names (stock BehaviorTree.CPP loaded into
this process unless $ROBOT_BT_ENGINE says otherwise; `engine="python"` / `--engine python` is robot_bt's hand-written
engine for one run). Which engine, and why one: robot_bt_agent/feedback/2026-12-02-the-tree-engine-is-not-ours-to-hand-roll.md.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any

from robot_skills.skills.belt_search import BeltSearch, ItemsInView

TREE = "SearchBelt"
REPO = Path(__file__).resolve().parents[1]  # src/robot_skills: the layered tree folder robot_bt loads
SETTINGS = ("step_mm", "cap_mm", "speed_mm_s", "look_while_moving", "keep_position")


@dataclass(frozen=True)
class BeltSearchRun:
    result: str  # SUCCESS / FAILURE
    look: ItemsInView | None  # the look that found an item, or the last look
    why: str  # empty on SUCCESS
    search: BeltSearch | None  # the search as it ended: legs begun, travel, furthest offset
    position_mm: float | None  # where the belt stands now
    last_error: str = ""
    rows: tuple = ()
    engine: str = ""  # the engine that ticked the tree: "cpp" (stock BehaviorTree.CPP) or "python" (robot_bt's own)

    @property
    def found(self) -> bool:
        return self.result == "SUCCESS"

    def to_dict(self) -> dict[str, Any]:
        search = self.search
        return {
            "engine": self.engine, "result": self.result, "found": self.found, "why": self.why, "last_error": self.last_error,
            "position_mm": self.position_mm,
            "offset_mm": None if search is None or self.position_mm is None else self.position_mm - search.start_mm,
            "start_mm": None if search is None else search.start_mm,
            "legs": None if search is None else search.leg, "travelled_mm": None if search is None else search.travelled_mm,
            "furthest_mm": None if search is None else search.furthest_mm,
            "look": None if self.look is None else {k: v for k, v in asdict(self.look).items() if k != "raw"},
        }


def search_belt(cell, *, step_mm: float | None = None, cap_mm: float | None = None, speed_mm_s: float | None = None,
                look_while_moving: bool | None = None, keep_position: bool | None = None,
                repo: str | Path | None = None, trace: str | Path | None = None,
                engine: str | None = None) -> BeltSearchRun:
    """One search on `cell` (parts belt, look, events; clock_s and wait_s; open/close if it has them). Unset settings
    take the tree's defaults (100 mm, 500 mm, 20 mm/s, watching on, back to the start). `engine`: "cpp" or "python",
    default robot_bt's (`engine_of(None)`)."""
    from robot_behaviour_tree.repo import Repo
    from robot_behaviour_tree.run import TraceWriter, engine_of

    chosen = engine_of(engine)  # WHY first: a wrong engine is refused before the belt is opened

    given = {"step_mm": step_mm, "cap_mm": cap_mm, "speed_mm_s": speed_mm_s, "look_while_moving": look_while_moving,
             "keep_position": keep_position}
    board = {k: v for k, v in given.items() if v is not None}
    writer = TraceWriter(trace) if trace is not None else None
    opened = False
    try:
        if callable(getattr(cell, "open", None)):
            cell.open()
            opened = True
        result, bb, rows = _tick_to_done(Repo.load(repo or REPO), board, cell, writer, chosen)
        position = cell.belt.position_mm()
    finally:
        if opened:
            cell.close()
        if writer is not None:
            writer.close()
    return BeltSearchRun(result=result, look=bb.get("look"), why="" if result == "SUCCESS" else str(bb.get("why") or ""),
                         search=bb.get("search"), position_mm=position, last_error=str(bb.get("last_error") or ""),
                         rows=tuple(rows), engine=chosen)


def _tick_to_done(repo, board: dict, cell, on_row, engine: str) -> tuple[str, dict, list[dict]]:
    """Tick SearchBelt from `board` with `cell` as the robot until SUCCESS or FAILURE: (result, blackboard, rows).

    WHY run_cpp.run_to_completion and not run.BehaviorTree: the task reads the leaves' own objects off the blackboard
    (ItemsInView, BeltSearch); BehaviorTree hands back a BTState whose blackboard is JSON. The clock starts at the
    cell's own (`robot_now`), as robot_bt's engine reads the robot's clock on every tick."""
    if engine == "cpp":
        from robot_behaviour_tree.run_cpp import robot_now, run_to_completion

        done = run_to_completion(repo, TREE, board, robot=cell, start_s=robot_now(cell), on_row=on_row)
        return done.result, done.blackboard, done.rows
    from robot_behaviour_tree.engine import Simulator  # the hand-written engine: the one-run way back (`engine="python"`)

    sim = Simulator(repo, TREE, board, robot=cell, on_row=on_row, snapshots=False)
    result = sim.run()
    return result, sim.blackboard, sim.rows


def _plain(value):
    if is_dataclass(value):
        return asdict(value)
    return str(value)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Search the belt (expanding zigzag) until an item is in view.")
    ap.add_argument("--cell", required=True, help="<module>:<factory>: the cell (belt, look, events parts)")
    ap.add_argument("--step-mm", type=float, help="each turn reaches this much further out (default 100)")
    ap.add_argument("--cap-mm", type=float, help="never further than this from the start (default 500)")
    ap.add_argument("--speed-mm-s", type=float, help="belt speed per leg (default 20; belt-net moves at its own)")
    ap.add_argument("--no-watch", action="store_true", help="look at the turnarounds only (a slow look)")
    ap.add_argument("--keep-position", action="store_true", help="found nothing: leave the belt where it ended")
    ap.add_argument("--json", help="also write the result here")
    ap.add_argument("--engine", choices=("cpp", "python"),
                    help="the tree engine (default robot_bt's: $ROBOT_BT_ENGINE, else stock BehaviorTree.CPP)")
    a = ap.parse_args(argv)
    module, _, factory = a.cell.partition(":")
    try:
        cell = getattr(importlib.import_module(module), factory)()
        run = search_belt(cell, step_mm=a.step_mm, cap_mm=a.cap_mm, speed_mm_s=a.speed_mm_s,
                          look_while_moving=False if a.no_watch else None, keep_position=True if a.keep_position else None,
                          engine=a.engine)
    except Exception as error:  # noqa: BLE001 - a search that never started says why and exits 2
        print(json.dumps({"result": "ERROR", "found": False, "why": f"{type(error).__name__}: {error}"}))
        return 2
    doc = run.to_dict()
    text = json.dumps(doc, default=_plain)
    if a.json:
        Path(a.json).write_text(text + "\n")
    print(text)
    return 0 if run.found else 1


__all__ = ["REPO", "SETTINGS", "TREE", "BeltSearchRun", "search_belt"]


if __name__ == "__main__":
    sys.exit(main())
