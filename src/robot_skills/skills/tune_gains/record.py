"""Recording a result: one pidtuna `TierRecord` appended to the ledger, and memory's `pid_gains` updated to match it (contract §4).

    gains_memory, digest = record_tier(ledger_path, "bench", documents, gains, model_version=..., data_source=...)

WHY the ledger and memory move together: memory says which gains the robot runs for which model; the ledger says where each came from
(tier, model version, data source, UTC stamp, the record it was seeded from). A memory entry names its record's digest, so the two can
always be checked against each other. WHY never a model update (contract §1): the ledger gets tier records only; a `ModelUpdate`
would be a change to the calibrated model, which this skill may not make.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def record_tier(ledger_path: str, tier: str, documents: Mapping[str, Mapping[str, Any]], gains: Mapping[str, Mapping[str, Any]], *,
                model_version: str, data_source: str, parent: str | None = None, notes: Any = (),
                memory: Mapping[str, Any] | None = None) -> tuple[dict[str, Any], str]:
    """Append ONE TierRecord holding every joint's document; return (memory's `pid_gains` with those joints updated, its digest).

    `gains[joint]` = {kp, kd, ki, ilimit[, kept_as_found]}: EFFECTIVE gains (contract §11 R4) and the integral the board RUNS (§11 R3:
    ki 0 / ilimit 0 for a written PD, the as-found ki / ilimit for a keep)."""
    from pidtuna.tiers import Ledger, record, utc_stamp  # noqa: PLC0415

    stamp = utc_stamp()
    item = record(tier, {joint: dict(document) for joint, document in documents.items()}, model_version=model_version,
                  data_source=data_source, parent=parent, stamp=stamp, notes=tuple(str(note) for note in notes))
    digest = Ledger(ledger_path).add(item)
    updated = {joint: dict(entry) for joint, entry in (memory or {}).items()}
    for joint, entry in gains.items():
        ilimit = entry.get("ilimit")
        updated[joint] = {"kp": float(entry["kp"]), "kd": float(entry["kd"]), "ki": float(entry.get("ki") or 0.0),
                          "ilimit": None if ilimit is None else float(ilimit), "kept_as_found": bool(entry.get("kept_as_found", False)),
                          "tier": tier, "model_digest": model_version, "data_source": data_source, "stamp": stamp, "record": digest}
        if entry.get("as_found_unsafe"):
            updated[joint]["as_found_unsafe"] = str(entry["as_found_unsafe"])  # contract §11 R5: why the as-found was not kept
    return updated, digest


__all__ = ["record_tier"]
