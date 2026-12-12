"""Calibrate the conveyor in one call: tick the CalibrateConveyor subtree on a cell, get one result and the captures to keep.

    run = calibrate_conveyor(cell, previous=load_state(path))      # previous: what the last run captured (None: nothing)
    run.conveyor.record      # <folder>/evidence.json: open it in robot_dashboards' belt_fit
    run.ran                  # the actions that ran: a second run with valid captures runs only FitConveyor
    save_state(path, run)    # the captures the next run starts from

    python -m robot_skills.tasks.calibrate_conveyor --cell <module>:<factory> --state <state.json> [--charuco]

WHY (Zach 2026-12-02: "I want to just be able to run like conveyor belt calibration and then for it to all kinda just run ...
very pure and functional"): state in, a new state and one result out, like robot_bt's run_until_done. The cell is the
deployment's driver: sim and real are one switch (examples/bam_fb/conveyor_cell_sim.py is the twin's; the real one binds the
touch kit). What it must offer is the leaves' calls: calibration_context(), background_requests(), newest_background(),
charuco_cameras(), run_charuco_sweep(seq), conveyor_nominal(), touch_reach(touch, travel), touch_layout(), touch_settings(),
run_touch_off(spec), keep_touch_set(doc), joint_names, fit_conveyor(...), clock_s().

The engine is robot_bt's (the one that ticks Python leaves in a Python process today; robot_bt's README says which engine runs
where): the tree is stock BehaviorTree.CPP v4 XML and nothing here adds a node.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from robot_skills.skills.calibrate.calibration_capture import CalibrationCapture
from robot_skills.skills.calibrate.conveyor_calibration import ConveyorCalibration

TREE = "CalibrateConveyor"
REPO = Path(__file__).resolve().parents[1]          # src/robot_skills: the layered tree folder robot_bt loads
CAPTURES = ("background", "charuco", "touch_set")
STATE_SCHEMA = "bam-conveyor-calibration-state/1"


@dataclass(frozen=True)
class ConveyorRun:
    result: str                                       # SUCCESS / FAILURE
    conveyor: ConveyorCalibration | None
    captures: Mapping[str, dict | None]               # what the next run starts from (CalibrationCapture dicts)
    ran: tuple[str, ...] = ()                         # the actions that completed, in order
    why: Mapping[str, str] = field(default_factory=dict)   # each IsCaptureValid's reason ("" = it held)
    last_error: str = ""
    rows: tuple = ()                                  # the engine's transition trace

    def to_dict(self) -> dict[str, Any]:
        return {"schema": STATE_SCHEMA, "result": self.result, "ran": list(self.ran), "why": dict(self.why),
                "last_error": self.last_error, "captures": dict(self.captures),
                "conveyor": None if self.conveyor is None else self.conveyor.to_dict()}


def _plain(value) -> dict | None:
    capture = CalibrationCapture.of(value)
    return None if capture is None else capture.to_dict()


def calibrate_conveyor(cell, previous: Mapping[str, Any] | None = None, *, use_charuco: bool = False,
                       repo: str | Path | None = None, trace: str | Path | None = None) -> ConveyorRun:
    """One run of the subtree on `cell`, starting from `previous` captures (a state dict or ConveyorRun.to_dict()).
    `trace`: also write the engine's transition trace as JSON lines (robot_bt `view --record` replays it)."""
    from robot_behaviour_tree.engine import Simulator
    from robot_behaviour_tree.repo import Repo
    from robot_behaviour_tree.run import TraceWriter

    prior = dict((previous or {}).get("captures", previous or {}))
    board = {k: _plain(prior.get(k)) for k in CAPTURES}
    board["use_charuco"] = bool(use_charuco)
    writer = TraceWriter(trace) if trace is not None else None
    sim = Simulator(Repo.load(repo or REPO), TREE, board, robot=cell, on_row=writer)
    try:
        result = sim.run()
    finally:
        if writer is not None:
            writer.close()
    bb = sim.blackboard
    ran = tuple(r["node"] for r in sim.rows if r.get("status") == "SUCCESS" and r.get("kind") == "action")
    conveyor = bb.get("conveyor")
    if conveyor is not None and not isinstance(conveyor, ConveyorCalibration):
        conveyor = ConveyorCalibration.from_dict(conveyor)
    why = {k: str(bb.get(k)) for k in ("background_why", "charuco_why", "touch_why") if k in bb}
    return ConveyorRun(result=result, conveyor=conveyor, captures={k: _plain(bb.get(k)) for k in CAPTURES}, ran=ran, why=why,
                       last_error=str(bb.get("last_error") or ""), rows=tuple(sim.rows))


def load_state(path) -> dict | None:
    p = Path(path)
    if not p.exists():
        return None
    doc = json.loads(p.read_text())
    if doc.get("schema") != STATE_SCHEMA:
        raise ValueError(f"{p}: not a {STATE_SCHEMA} state")
    return doc


def save_state(path, run: ConveyorRun) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(run.to_dict(), indent=1, default=str) + "\n")
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run the CalibrateConveyor subtree on a cell and print its result.")
    ap.add_argument("--cell", required=True, help="<module>:<factory>, the deployment's cell driver (no arguments)")
    ap.add_argument("--state", required=True, help="the state file: read if it exists, written after the run")
    ap.add_argument("--charuco", action="store_true", help="sweep a ChArUco board too (off by default)")
    a = ap.parse_args(argv)
    module, _, factory = a.cell.partition(":")
    cell = getattr(importlib.import_module(module), factory)()
    run = calibrate_conveyor(cell, load_state(a.state), use_charuco=a.charuco)
    save_state(a.state, run)
    print(json.dumps({"result": run.result, "ran": run.ran, "why": run.why, "record": run.conveyor and run.conveyor.record,
                      "detail": run.conveyor and run.conveyor.detail, "last_error": run.last_error}, indent=1))
    return 0 if run.result == "SUCCESS" else 1


__all__ = ["CAPTURES", "STATE_SCHEMA", "TREE", "ConveyorRun", "calibrate_conveyor", "load_state", "save_state"]


if __name__ == "__main__":
    sys.exit(main())

