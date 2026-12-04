"""ConveyorCalibration: what the CalibrateConveyor tree returns, one value a picker or a viewer loads.

    result.record          # <folder>/evidence.json, bam-calibration-evidence/1: open it in robot_dashboards' belt_fit
    result.joint_space     # <folder>/belt_joint_space.json, bam-belt-joint-space/1: the belt as a keep-out on the arm's joints
    result.belt            # robot_models BeltPlane: the touch fit's tangent plane at the reference, in the arm's commanded chart
    result.fit             # the touch fit's numbers (bam-conveyor-fit/1 params + derived: height, tilts, crown, sag, rails)
    result.touches         # touches by surface: {"belt": 16, "rail_left_top": 3, ...}
    result.captures        # what it was fitted from: kind -> stamp_utc
    result.valid_until_utc # the soonest any of its captures expires (they also expire on a re-homing or a moved camera)

WHY a record folder and not the numbers alone (Zach 2026-12-02: "what we get out is like result that we can load into the
viser viewer. very pure and functional"): the folder is the frozen bam-calibration-evidence/1 shape every belt viewer already
reads; this value only points at it and carries the few numbers a caller acts on.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ConveyorCalibration:
    ok: bool
    detail: str
    record: str = ""
    joint_space: str = ""
    belt: Any = None                     # robot_models.results.BeltPlane | None
    fit: Mapping[str, Any] = field(default_factory=dict)
    touches: Mapping[str, int] = field(default_factory=dict)
    captures: Mapping[str, str] = field(default_factory=dict)
    valid_until_utc: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "detail": self.detail, "record": self.record, "joint_space": self.joint_space,
                "belt": None if self.belt is None else self.belt.to_dict(), "fit": dict(self.fit),
                "touches": dict(self.touches), "captures": dict(self.captures), "valid_until_utc": self.valid_until_utc}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ConveyorCalibration:
        belt = data.get("belt")
        if belt is not None:
            from robot_models.results import BeltPlane

            belt = BeltPlane.from_dict(belt)
        return cls(ok=bool(data["ok"]), detail=str(data.get("detail", "")), record=str(data.get("record", "")),
                   joint_space=str(data.get("joint_space", "")), belt=belt, fit=dict(data.get("fit") or {}),
                   touches=dict(data.get("touches") or {}), captures=dict(data.get("captures") or {}),
                   valid_until_utc=str(data.get("valid_until_utc", "")))


__all__ = ["ConveyorCalibration"]
