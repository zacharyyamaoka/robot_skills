"""CalibrationCapture: one captured input of a calibration (a background map, a ChArUco sweep, a touch set) and the rule that
says whether it still holds.

    touch_set = CalibrationCapture("touch", stamp_utc="2026-12-02T11:43:14Z", valid_on={"homed": "2026-12-02T08:01:55Z"},
                                   max_age_s=86400.0, path=".../touches.json", count=28)
    touch_set.stale_reason(now_utc, {"homed": homed_now})   # "" while it holds, else one line why not
    touch_set.holds(now_utc, {"homed": homed_now})

WHY "captured" means STILL VALID, not present (Zach 2026-12-02: "check if the conveyor belt surface has been felt"; the
rule is today's real gate, ~/.local/share/bam_rig_plans/pick_fast/lib/belt_homed_stale.py): a touch set taken on one
homing says nothing once the arm is re-homed (a power cycle moves every joint zero), and nothing after max_age_s. The
same rule, with the camera's pose in place of the arm's homing, judges what the camera captured:

- touch:      valid_on {"homed": <the full-arm homed stamp it was touched on>}, max 24 h (the real gate's max_age_s);
- background: valid_on {"hand_eye": <the camera pose record it was captured under>}, max 24 h. WHY the hand-eye and not the
              homing: the map is depth pixels of the empty belt; they reach the arm's frame only through the camera's pose, so a
              camera moved or re-calibrated since makes it a picture of somewhere else, while a re-homed arm changes nothing in
              it. WHY 24 h: the belt it measures drifts on the touch set's time scale (the camera's plane moved 1.0-1.6 mm with
              the belt between 09:18Z and 10:16Z on 2026-12-02, fly_touch notes), so neither outlives the other;
- charuco:    valid_on {"hand_eye": ...}, max 24 h (a board seen through the same camera, the same reasons).

Fail closed: no capture, an unreadable stamp, or a context key the caller cannot supply counts as stale. Pure: the caller
passes the clock and the current stamps; nothing here reads a file.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

DAY_S = 86400.0
KINDS = ("background", "charuco", "touch")
#: what each kind holds on (CalibrationCapture's WHY)
VALID_ON = {"background": ("hand_eye",), "charuco": ("hand_eye",), "touch": ("homed",)}


def utc_of(stamp: str) -> dt.datetime:
    return dt.datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)


def utc_stamp(when: dt.datetime) -> str:
    return when.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class CalibrationCapture:
    """One capture. `valid_on`: the context stamps it was taken under (it holds only while each is unchanged);
    `max_age_s`: it holds at most this long after `stamp_utc`; `path`: where its data is; `count`: how many items (frames,
    touches); `detail`: one line for people; `data`: small JSON the fit needs back (never arrays)."""

    kind: str
    stamp_utc: str
    valid_on: Mapping[str, str] = field(default_factory=dict)
    max_age_s: float = DAY_S
    path: str = ""
    count: int = 0
    detail: str = ""
    data: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"capture kind {self.kind!r} is not one of {KINDS}")
        if not self.max_age_s > 0:
            raise ValueError("a capture's max_age_s must be positive")

    def stale_reason(self, now_utc: str, current: Mapping[str, str | None]) -> str:
        """"" while this capture holds; else why not, in one line (the first broken rule)."""
        for key, then in self.valid_on.items():
            now = current.get(key)
            if now is None:
                return f"{self.kind}: the current {key} stamp is unknown (fail closed)"
            if str(now) != str(then):
                return f"{self.kind}: taken on {key} {then}, now {now}: capture it again"
        missing = [key for key in VALID_ON[self.kind] if key not in self.valid_on]
        if missing:
            return f"{self.kind}: it names no {missing[0]} stamp to hold on (fail closed)"
        try:
            age_s = (utc_of(now_utc) - utc_of(self.stamp_utc)).total_seconds()
        except (TypeError, ValueError) as error:
            return f"{self.kind}: unreadable stamp ({error})"
        if age_s < 0:
            return f"{self.kind}: stamped {self.stamp_utc}, after now ({now_utc}): a clock is wrong (fail closed)"
        if age_s > self.max_age_s:
            return f"{self.kind}: taken {age_s / 3600:.1f} h ago, over its {self.max_age_s / 3600:g} h limit: capture it again"
        return ""

    def holds(self, now_utc: str, current: Mapping[str, str | None]) -> bool:
        return self.stale_reason(now_utc, current) == ""

    def valid_until_utc(self) -> str:
        return utc_stamp(utc_of(self.stamp_utc) + dt.timedelta(seconds=self.max_age_s))

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "stamp_utc": self.stamp_utc, "valid_on": dict(self.valid_on), "max_age_s": self.max_age_s,
                "path": self.path, "count": self.count, "detail": self.detail, "data": dict(self.data)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CalibrationCapture:
        return cls(kind=data["kind"], stamp_utc=data["stamp_utc"], valid_on=dict(data.get("valid_on") or {}),
                   max_age_s=float(data.get("max_age_s", DAY_S)), path=str(data.get("path", "")),
                   count=int(data.get("count", 0)), detail=str(data.get("detail", "")), data=dict(data.get("data") or {}))

    @classmethod
    def of(cls, value: Any) -> CalibrationCapture | None:
        """A blackboard value as a capture: the capture itself, its dict (a saved state), or None (nothing captured)."""
        if value is None or isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            return cls.from_dict(value)
        raise TypeError(f"not a calibration capture: {type(value).__name__}")


def capture_stale_reason(capture: Any, now_utc: str, current: Mapping[str, str | None]) -> str:
    """The rule for a blackboard value: "" when it is a capture that still holds; else why not (None: never captured)."""
    found = CalibrationCapture.of(capture)
    if found is None:
        return "never captured"
    return found.stale_reason(now_utc, current)


__all__ = ["CalibrationCapture", "DAY_S", "KINDS", "VALID_ON", "capture_stale_reason", "utc_of", "utc_stamp"]
