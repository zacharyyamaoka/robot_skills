"""The blackboard keys TuneGains reads and the memory it keeps (contract §4), and the small helpers every leaf shares.

Inputs: `stage`, `pid_targets_path`, `pid_tuning_ledger`, `pid_allow_board_write`, `pid_compare_feedforward`, `pid_objective`,
`pid_deployment_logs`, plus two optional ones this package adds: `pid_ff_only` (None = score FF only where it is allowed, True = insist,
False = skip) and `pid_joints` (tune only these). Memory: `pid_gains`, `pid_board_backup`, `pid_tuning_ledger`, `pid_canary`,
`pid_tuning_report`. Working values of one run: `pid_tuned` (the bench's result before it is recorded), `pid_proposal` (a deployed
proposal before it is applied), `pid_proposal_changes` and `pid_canary_keep` (the flags the deployed tree branches on).

Everything kept is JSON: a non-finite float is stored as None (`finite`), and `score_from` reads it back as NaN.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from dataclasses import fields
from typing import Any

GAINS, BACKUP, LEDGER, CANARY, REPORT = "pid_gains", "pid_board_backup", "pid_tuning_ledger", "pid_canary", "pid_tuning_report"
TARGETS, ALLOW, COMPARE, OBJECTIVE, LOGS = "pid_targets_path", "pid_allow_board_write", "pid_compare_feedforward", "pid_objective", "pid_deployment_logs"
FF_ONLY, JOINTS, TUNED, PROPOSAL = "pid_ff_only", "pid_joints", "pid_tuned", "pid_proposal"
PROPOSAL_CHANGES, CANARY_KEEP = "pid_proposal_changes", "pid_canary_keep"
STAGES = ("bench", "deployed")


def flag(value: Any, default: bool) -> bool:
    """A blackboard flag: None (unset) -> `default`; True / "true" / 1 -> True; anything else False."""
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return bool(value)


def finite(value: Any) -> Any:
    """JSON-ready: a non-finite float becomes None, mappings and sequences recursively; numpy scalars become Python numbers."""
    if isinstance(value, Mapping):
        return {str(key): finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(item) for item in value]
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def score_dict(score: Any) -> dict[str, Any] | None:
    """A pidtuna Score as `Score.as_dict()`, JSON-ready (non-finite -> None)."""
    return None if score is None else finite(score.as_dict())


def score_from(document: Mapping[str, Any] | None) -> Any:
    """The pidtuna Score `score_dict` wrote (None -> NaN in its float fields)."""
    if document is None:
        return None
    from pidtuna import Score  # noqa: PLC0415

    values = {}
    for item in fields(Score):
        if item.name not in document:
            continue
        value = document[item.name]
        if item.name == "by_class":
            value = {key: math.nan if entry is None else entry for key, entry in dict(value or {}).items()}
        elif value is None and item.name not in ("complete",):
            value = math.nan
        values[item.name] = value
    return Score(**values)


def gains_dict(gains: Any) -> dict[str, float]:
    return {"kp": float(gains.kp), "kd": float(gains.kd)}


def gains_from(entry: Mapping[str, Any]) -> Any:
    from pidtuna import Gains  # noqa: PLC0415

    return Gains(kp=float(entry["kp"]), kd=float(entry["kd"]))


def objective_of(value: Any) -> Any:
    """`pid_objective` (a dict of pidtuna Objective fields, or None) as an Objective."""
    from pidtuna import Objective  # noqa: PLC0415

    if value is None:
        return Objective()
    if isinstance(value, Objective):
        return value
    known = {item.name for item in fields(Objective)}
    unknown = sorted(set(value) - known)
    if unknown:
        raise ValueError(f"pid_objective: {unknown} are not pidtuna Objective fields")
    return Objective(**dict(value))


def objective_dict(objective: Any) -> dict[str, Any]:
    return {item.name: getattr(objective, item.name) for item in fields(objective)}


def thawed(value: Any) -> Any:
    """A blackboard value as plain, mutable Python (a saved BTState hands back frozen mappings and tuples)."""
    if isinstance(value, Mapping):
        return {key: thawed(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [thawed(item) for item in value]
    return copy.deepcopy(value) if isinstance(value, list) else value


def report_of(params: Mapping[str, Any], stage: str) -> dict[str, Any]:
    """This run's report so far (`pid_tuning_report`), or a fresh one for `stage`: a copy the leaf updates and returns."""
    current = params.get(REPORT)
    if isinstance(current, Mapping) and current.get("stage") == stage:
        report = thawed(current)
    else:
        report = {"stage": stage, "result": "", "tuned": False, "notes": [], "joints": {}}
    report.setdefault("notes", [])
    report.setdefault("joints", {})
    return report


def joint_report(report: dict[str, Any], joint: str) -> dict[str, Any]:
    """The report's entry for `joint`, with every field the contract names (None until a step fills it)."""
    entry = report["joints"].setdefault(joint, {})
    for name in ("as_found", "seed", "deployed", "before", "after", "held_out_tapes", "log_dir", "comparison", "model_stale", "drift",
                 "proposal", "canary"):
        entry.setdefault(name, None)
    return entry


__all__ = ["ALLOW", "BACKUP", "CANARY", "CANARY_KEEP", "COMPARE", "FF_ONLY", "GAINS", "JOINTS", "LEDGER", "LOGS", "OBJECTIVE", "PROPOSAL",
           "PROPOSAL_CHANGES", "REPORT", "STAGES", "TARGETS", "TUNED", "finite", "flag", "gains_dict", "gains_from", "joint_report",
           "objective_dict", "objective_of", "report_of", "score_dict", "score_from", "thawed"]
