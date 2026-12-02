"""ProbeSwipe: one planned slide in contact."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ._values import UNIT_TOLERANCE, dot, face_key, number, points, text, unit, xyz


@dataclass(frozen=True)
class ProbeSwipe:
    """One straight slide across one face, in contact at `force_n`, recording a contact every `spacing_m` of travel.
    `start_xyz_m` and `end_xyz_m` are nominal SURFACE points (what FollowSurfaceSpec is given), `normal` the face's
    nominal outward normal, so the line lies in the face.

    - `name`: "<element>/<p<i>:face>/s<line>"; `surface` and `face` as on a ProbeTap.
    - `via_xyz_m`: the waypoints of the leg that brings the probe to the lifted point above `start_xyz_m`."""

    name: str
    surface: str
    element: str
    face: str
    start_xyz_m: tuple[float, float, float]
    end_xyz_m: tuple[float, float, float]
    normal: tuple[float, float, float]
    spacing_m: float
    force_n: float
    speed_m_s: float
    via_xyz_m: tuple[tuple[float, float, float], ...] = ()

    def __post_init__(self) -> None:
        put = object.__setattr__
        for label in ("name", "surface", "element", "face"):
            text(getattr(self, label), f"ProbeSwipe.{label}")
        face_key(self.surface, self.element, self.face, "ProbeSwipe")
        put(self, "start_xyz_m", xyz(self.start_xyz_m, "ProbeSwipe.start_xyz_m"))
        put(self, "end_xyz_m", xyz(self.end_xyz_m, "ProbeSwipe.end_xyz_m"))
        put(self, "normal", unit(self.normal, "ProbeSwipe.normal"))
        put(self, "spacing_m", number(self.spacing_m, "ProbeSwipe.spacing_m", above=0.0))
        put(self, "force_n", number(self.force_n, "ProbeSwipe.force_n", above=0.0))
        put(self, "speed_m_s", number(self.speed_m_s, "ProbeSwipe.speed_m_s", above=0.0))
        put(self, "via_xyz_m", points(self.via_xyz_m, "ProbeSwipe.via_xyz_m"))
        line = tuple(e - s for s, e in zip(self.start_xyz_m, self.end_xyz_m, strict=True))
        if not math.sqrt(dot(line, line)) > UNIT_TOLERANCE:
            raise ValueError(f"ProbeSwipe {self.name!r}: the slide has no length (start = end = {self.start_xyz_m})")
        if abs(dot(line, self.normal)) > UNIT_TOLERANCE:
            raise ValueError(f"ProbeSwipe {self.name!r}: the slide must lie in its face (start -> end is "
                             f"{dot(line, self.normal):+.6f} m along the normal)")

    @property
    def length_m(self) -> float:
        return math.dist(self.start_xyz_m, self.end_xyz_m)

    @property
    def direction(self) -> tuple[float, float, float]:
        """The unit direction of travel, start -> end."""
        length = self.length_m
        return tuple((e - s) / length for s, e in zip(self.start_xyz_m, self.end_xyz_m, strict=True))  # type: ignore[return-value]

    @property
    def approach(self) -> tuple[float, float, float]:
        """The direction the probe presses: minus the normal (what a ProbeTap stores as `approach`)."""
        return tuple(-n for n in self.normal)  # type: ignore[return-value]

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "surface": self.surface, "element": self.element, "face": self.face,
                "start_xyz_m": list(self.start_xyz_m), "end_xyz_m": list(self.end_xyz_m), "normal": list(self.normal),
                "spacing_m": self.spacing_m, "force_n": self.force_n, "speed_m_s": self.speed_m_s,
                "via_xyz_m": [list(via) for via in self.via_xyz_m]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProbeSwipe:
        return cls(name=data["name"], surface=data["surface"], element=data["element"], face=data["face"],
                   start_xyz_m=data["start_xyz_m"], end_xyz_m=data["end_xyz_m"], normal=data["normal"],
                   spacing_m=data["spacing_m"], force_n=data["force_n"], speed_m_s=data["speed_m_s"],
                   via_xyz_m=data.get("via_xyz_m", ()))


__all__ = ["ProbeSwipe"]
