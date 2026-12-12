"""Credit a gate to a slot only on that slot's own drives.

A driver that measures several slots at once (the pilot's seven-drive A3/A4 run spans the wrist slot `arm` and the
five-bar slot `fivebar`) says which drives it measured (`evidence["measured_drives"]`, joint names) and which drives
each must-fail control moved (`evidence["controls"][<id>]["drives"]`, with `caught`). For a slot that names its drives
(Deployment DB `Slot.drives`):

- a gate that measured none of the slot's drives is not_run for that slot, whatever it read elsewhere;
- a pass stands only with a caught control on one of the slot's own drives; else it is not_run (nothing showed this
  slot's part of the measurement can go red).

Evidence that names no measured drives is left as it is (drivers written before this rule).
WHY (the roadmap coordinator, 2026-12-11): the seven-drive run with its only control on J2 was credited to `arm`.
"""

from __future__ import annotations


def credit(status: str, evidence: dict, drives: dict) -> tuple[str, dict]:
    """(status, evidence) for one slot whose own drives are `drives` ({joint: can id}; empty: not judged)."""
    measured = evidence.get("measured_drives")
    if not drives or measured is None:
        return status, evidence
    own = sorted(drives)
    if not set(own) & set(measured):
        return "not_run", {**evidence, "reason": f"not measured on this slot's drives {own} (measured {list(measured)})",
                           "uncredited_status": status}
    if status != "pass":
        return status, evidence
    controls = evidence.get("controls") or {}
    on_slot = [name for name, c in controls.items() if c.get("caught") and set(own) & set(c.get("drives") or ())]
    if not on_slot:
        tried = {name: {"drives": c.get("drives"), "caught": c.get("caught")} for name, c in controls.items()}
        return "not_run", {**evidence, "uncredited_status": status,
                           "reason": f"no caught must-fail control on this slot's own drives {own} (controls: {tried})"}
    return status, {**evidence, "slot_controls": on_slot}


__all__ = ["credit"]
