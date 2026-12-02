"""ProbeTap: one planned guarded touch."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ._values import UNIT_TOLERANCE, dot, face_key, joints, points, text, unit, xyz


@dataclass(frozen=True)
class ProbeTap:
    """One perpendicular touch on one face. The probe sphere's CENTRE starts at `start_xyz_m`, off the nominal face
    by standoff + probe radius along its outward `normal`, and moves along `approach` (= -normal) until it meets the
    surface. `seed_point_xyz_m` is the nominal surface point it aims at.

    - `name`: "<element>/<p<i>:face>/<index>", unique in its plan.
    - `surface`: the resolved face key "<element>:p<i>:<face>" (what contacts and fits group by); `face` is
      touch_scene's "p<i>:<face>".
    - `via_xyz_m`: the waypoints of the leg that brings the probe to this tap's lifted top (start - approach x the
      plan's travel_m), in the order they are passed.
    - `joints`: the robot's joint angles at the start (rad, order `ProbeSurfacesPlan.joint_names`) when the planner
      was given a robot; None without one.

    WHY perpendicular is enforced here (touch_scene's reason, Zach 2026-12-01: "approaches each post surface
    perpendicular to it"): along the normal the measured travel reads the face's offset directly and the probe does
    not slide, so a tap whose approach is not minus its normal is a different measurement and is refused."""

    name: str
    surface: str
    element: str
    face: str
    start_xyz_m: tuple[float, float, float]
    approach: tuple[float, float, float]
    seed_point_xyz_m: tuple[float, float, float]
    normal: tuple[float, float, float]
    via_xyz_m: tuple[tuple[float, float, float], ...] = ()
    joints: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        put = object.__setattr__
        for label in ("name", "surface", "element", "face"):
            text(getattr(self, label), f"ProbeTap.{label}")
        face_key(self.surface, self.element, self.face, "ProbeTap")
        put(self, "start_xyz_m", xyz(self.start_xyz_m, "ProbeTap.start_xyz_m"))
        put(self, "approach", unit(self.approach, "ProbeTap.approach"))
        put(self, "seed_point_xyz_m", xyz(self.seed_point_xyz_m, "ProbeTap.seed_point_xyz_m"))
        put(self, "normal", unit(self.normal, "ProbeTap.normal"))
        put(self, "via_xyz_m", points(self.via_xyz_m, "ProbeTap.via_xyz_m"))
        put(self, "joints", joints(self.joints, "ProbeTap.joints"))
        if any(abs(a + n) > UNIT_TOLERANCE for a, n in zip(self.approach, self.normal, strict=True)):
            raise ValueError(f"ProbeTap {self.name!r}: approach {self.approach} must be minus the normal {self.normal}")
        offset = tuple(s - p for s, p in zip(self.start_xyz_m, self.seed_point_xyz_m, strict=True))
        gap = dot(offset, self.normal)
        if gap <= 0.0 or any(abs(o - gap * n) > UNIT_TOLERANCE for o, n in zip(offset, self.normal, strict=True)):
            raise ValueError(f"ProbeTap {self.name!r}: the start must lie off the seed point along the outward normal "
                             f"(start - seed = {offset}, normal = {self.normal})")

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "surface": self.surface, "element": self.element, "face": self.face,
                "start_xyz_m": list(self.start_xyz_m), "approach": list(self.approach),
                "seed_point_xyz_m": list(self.seed_point_xyz_m), "normal": list(self.normal),
                "via_xyz_m": [list(via) for via in self.via_xyz_m],
                "joints": None if self.joints is None else list(self.joints)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProbeTap:
        return cls(name=data["name"], surface=data["surface"], element=data["element"], face=data["face"],
                   start_xyz_m=data["start_xyz_m"], approach=data["approach"],
                   seed_point_xyz_m=data["seed_point_xyz_m"], normal=data["normal"],
                   via_xyz_m=data.get("via_xyz_m", ()), joints=data.get("joints"))


__all__ = ["ProbeTap"]
