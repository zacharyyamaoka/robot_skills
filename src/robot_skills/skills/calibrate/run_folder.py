"""A calibration run's folder: `<calibration_dir>/<routine>-<UTC stamp>/` with every recording (`runs/*.npz`), the report (`report.json`,
always, pass or fail) and, on a pass only, the PROPOSED result (`<routine>.proposed.json`); and how a step's outcome reads.

WHY proposed and never applied (the brief, 2026-12-02): a calibration finds values; installing them (a board's config, the live
description, a gains file) is a separate, reviewed step. Nothing here writes outside the run folder.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def new_run_dir(root: str | Path, routine: str) -> Path:
    """A fresh folder for one routine's run (the stamp is the wall clock's, to the microsecond, so two runs never share one)."""
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime()) + f"{time.time() % 1:.6f}"[1:].replace(".", "_")
    folder = Path(root).expanduser() / f"{routine}-{stamp}Z"
    (folder / "runs").mkdir(parents=True, exist_ok=True)
    return folder


def jsonable(value: Any) -> Any:
    """Plain JSON data: numbers (NaN and inf as None), text, lists, string-keyed dicts."""
    import numpy as np

    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if value is None or isinstance(value, (bool, int, str)):
        return value
    return str(value)


def write_json(path: str | Path, data: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(jsonable(data), indent=1) + "\n")
    temporary.replace(path)
    return path


def save_runs(run_dir: str | Path, runs: Sequence[Any], prefix: str = "") -> list[Path]:
    """Each SequenceRun as `runs/<prefix><index>-<name>.npz`: t, position, velocity, effort, temperature (NaN where a board reports none)
    per state, joint names, and the steps (stamp, name) as JSON text."""
    import numpy as np

    written = []
    for index, run in enumerate(runs):
        states = list(run.states)
        names = tuple(states[0].name) if states else ()

        def column(field):
            rows = [getattr(state, field) for state in states]
            return np.array([np.full(len(names), np.nan) if row is None else np.asarray(row, float) for row in rows])

        slug = "".join(ch if ch.isalnum() else "_" for ch in str(run.name))[:60]
        path = Path(run_dir) / "runs" / f"{prefix}{index:02d}-{slug}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, t=np.array([state.header.stamp for state in states]), position=column("position"),
                            velocity=column("velocity"), effort=column("effort"), temperature=column("temperature"),
                            joint_names=np.array(names), status=np.array(str(run.status)),
                            steps=np.array(json.dumps([[float(stamp), str(name)] for stamp, name in run.steps])))
        written.append(path)
    return written


def step_outcome(why: str | None) -> str:
    """How a calibration step that stopped reads in the wizard's summary: "skipped: <why>" when nothing was measured wrong (the person
    did not answer in time, the payload is unknown), else "failed: <why>". WHY two words (Zach's Prusa wizard, Daily Note 2026-12-02): a
    skipped step is one to do again when someone is there; a failed one needs a look."""
    from robot_skills.skills.operator import NO_ANSWER

    reason = str(why or "").strip() or "the step failed and said nothing"
    return f"skipped: {reason}" if reason.startswith((NO_ANSWER, PAYLOAD_UNKNOWN)) else f"failed: {reason}"


PAYLOAD_UNKNOWN = "payload_unknown"  # the reason a step that needs an empty claw is skipped (it starts that step's why)


def report(run_dir: str | Path, routine: str, outcome: str, **details: Any) -> Path:
    """`<run_dir>/report.json`: the routine, its outcome (passed / skipped: why / failed: why), when, and whatever else it says."""
    return write_json(Path(run_dir) / "report.json", {"routine": routine, "outcome": outcome,
                                                      "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                                      **details})


def propose(run_dir: str | Path, routine: str, data: Mapping[str, Any]) -> Path:
    """`<run_dir>/<routine>.proposed.json` with status PROPOSED: found values for a reviewed install step, never applied here."""
    return write_json(Path(run_dir) / f"{routine}.proposed.json", {"status": "PROPOSED", "routine": routine,
                                                                     "created_unix_s": time.time(), **data})


__all__ = ["PAYLOAD_UNKNOWN", "jsonable", "new_run_dir", "propose", "report", "save_runs", "step_outcome", "write_json"]
