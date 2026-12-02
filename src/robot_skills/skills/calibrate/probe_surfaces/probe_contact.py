"""ProbeContact: one measured contact."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ._values import face_key, joints, number, text, unit, whole, xyz

HOW = ("tap", "follow")


@dataclass(frozen=True)
class ProbeContact:
    """Where the probe sphere's CENTRE was when it met a surface, on the face it was PLANNED for (a real runner does
    not know what it hit).

    - `name`: the tap's name; for a swipe "<swipe name>/<k>", k counting the contacts along the slide.
    - `surface` / `element` / `face`: the resolved face key "<element>:p<i>:<face>" and its parts (as ProbeTap).
    - `how`: "tap" | "follow".
    - `center_xyz_m`: the sphere's centre at contact, scene frame. `approach`: the unit direction it was pressing.
    - `joints`: THE RECORD — the joint angles at contact (rad, order `ProbeContacts.joint_names`); None when the
      executor has no arm (the geometric sim without a robot).
    - `travel_m` (tap): travel from the start to contact. `sigma_m`: the contact reading's standard deviation.
      `spread_m` / `samples`: the range and number of repeated samples behind a tap.

    WHY joints are the record and xyz a view (the 2026-12-02 contract): `center_xyz_m` is the joints seen through
    one kinematic model. A better arm model re-derives every centre from the same joints (`rederive_contacts`) and
    refits every surface with no new touch."""

    name: str
    surface: str
    element: str
    face: str
    how: str
    center_xyz_m: tuple[float, float, float]
    approach: tuple[float, float, float]
    probe_radius_m: float
    joints: tuple[float, ...] | None = None
    travel_m: float | None = None
    sigma_m: float | None = None
    spread_m: float | None = None
    samples: int = 0

    def __post_init__(self) -> None:
        put = object.__setattr__
        for label in ("name", "surface", "element", "face"):
            text(getattr(self, label), f"ProbeContact.{label}")
        face_key(self.surface, self.element, self.face, "ProbeContact")
        if self.how not in HOW:
            raise ValueError(f"ProbeContact.how must be one of {HOW}, got {self.how!r}")
        put(self, "center_xyz_m", xyz(self.center_xyz_m, "ProbeContact.center_xyz_m"))
        put(self, "approach", unit(self.approach, "ProbeContact.approach"))
        put(self, "probe_radius_m", number(self.probe_radius_m, "ProbeContact.probe_radius_m", above=0.0))
        put(self, "joints", joints(self.joints, "ProbeContact.joints"))
        if self.travel_m is not None:
            put(self, "travel_m", number(self.travel_m, "ProbeContact.travel_m"))
        for label in ("sigma_m", "spread_m"):
            if getattr(self, label) is not None:
                put(self, label, number(getattr(self, label), f"ProbeContact.{label}", at_least=0.0))
        put(self, "samples", whole(self.samples, "ProbeContact.samples", minimum=0))

    @property
    def surface_xyz_m(self) -> tuple[float, float, float]:
        """The surface point this contact implies: the centre plus one radius along the approach (exact when the
        true face is square to the approach; the fits use the centre against the face grown by the radius instead)."""
        return tuple(c + a * self.probe_radius_m for c, a in zip(self.center_xyz_m, self.approach, strict=True))  # type: ignore[return-value]

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "surface": self.surface, "element": self.element, "face": self.face,
                "how": self.how, "center_xyz_m": list(self.center_xyz_m), "approach": list(self.approach),
                "probe_radius_m": self.probe_radius_m, "joints": None if self.joints is None else list(self.joints),
                "travel_m": self.travel_m, "sigma_m": self.sigma_m, "spread_m": self.spread_m, "samples": self.samples}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProbeContact:
        return cls(name=data["name"], surface=data["surface"], element=data["element"], face=data["face"],
                   how=data["how"], center_xyz_m=data["center_xyz_m"], approach=data["approach"],
                   probe_radius_m=data["probe_radius_m"], joints=data.get("joints"), travel_m=data.get("travel_m"),
                   sigma_m=data.get("sigma_m"), spread_m=data.get("spread_m"), samples=data.get("samples", 0))


__all__ = ["HOW", "ProbeContact"]
