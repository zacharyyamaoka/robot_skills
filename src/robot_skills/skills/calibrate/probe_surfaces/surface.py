"""Surface: what to probe (an element of the CollisionScene, one of its faces or all of them, and the probe type)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ._values import number, text
from .follow import Follow
from .taps import Taps


@dataclass(frozen=True)
class Surface:
    """One selection: `element` is a CollisionScene element id; `face` names one of its faces the way the user
    writes it — "+z" / "-y" (primitive 0), "p1:+x" (primitive 1), "side@90" (a cylinder's side station), or "*" for
    every face — and `probe` is how to probe it (Taps or Follow). `inset_m` keeps the probe that far from the face's
    edges (None: the plan's default).

    WHY no `fit=` here (the 2026-12-02 contract, against the earlier sketch): what to fit — planes, the whole model,
    single parts — is the FIT stage's choice on the same contacts, so one probing run can be fitted several ways."""

    element: str
    face: str = "*"
    probe: Taps | Follow = Taps()
    inset_m: float | None = None

    def __post_init__(self) -> None:
        text(self.element, "Surface.element")
        text(self.face, "Surface.face")
        if not isinstance(self.probe, (Taps, Follow)):
            raise ValueError(f"Surface.probe must be Taps or Follow, got {type(self.probe).__name__}")
        if self.inset_m is not None:
            object.__setattr__(self, "inset_m", number(self.inset_m, "Surface.inset_m", at_least=0.0))

    @property
    def key(self) -> str:
        """`<element>:<face>` as the user wrote it ("belt:+z", "post_a:*"). The RESOLVED key a planned probe carries
        is `<element>:p<i>:<face>` (ProbeTap.surface): one per face, with the primitive index spelled out."""
        return f"{self.element}:{self.face}"

    def to_dict(self) -> dict[str, Any]:
        return {"element": self.element, "face": self.face, "probe": self.probe.to_dict(), "inset_m": self.inset_m}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Surface:
        probe = data.get("probe", {"kind": "taps"})
        kinds = {"taps": Taps, "follow": Follow}
        if probe.get("kind") not in kinds:
            raise ValueError(f"Surface.probe kind must be one of {tuple(kinds)}, got {probe.get('kind')!r}")
        return cls(element=data["element"], face=data.get("face", "*"), probe=kinds[probe["kind"]].from_dict(probe),
                   inset_m=data.get("inset_m"))


__all__ = ["Surface"]
