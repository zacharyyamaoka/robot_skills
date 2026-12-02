"""Follow: the probe type "continuous following"."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ._values import number, whole

ALONG = ("long", "short")


@dataclass(frozen=True)
class Follow:
    """Slide along a face in contact at a set force, recording one contact every `spacing_m` of travel: `lines`
    straight slides along the face's long (or short) axis, spread across the other one. Run by
    skills/contact/follow_surface.py (one FollowSurfaceSpec per line, `ProbeSurfacesPlan.swipe_specs`)."""

    lines: int = 2
    spacing_m: float = 0.010
    force_n: float = 10.0
    speed_m_s: float = 0.05
    along: str = "long"

    def __post_init__(self) -> None:
        object.__setattr__(self, "lines", whole(self.lines, "Follow.lines"))
        object.__setattr__(self, "spacing_m", number(self.spacing_m, "Follow.spacing_m", above=0.0))
        object.__setattr__(self, "force_n", number(self.force_n, "Follow.force_n", above=0.0))
        object.__setattr__(self, "speed_m_s", number(self.speed_m_s, "Follow.speed_m_s", above=0.0))
        if self.along not in ALONG:
            raise ValueError(f"Follow.along must be one of {ALONG}, got {self.along!r}")

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "follow", "lines": self.lines, "spacing_m": self.spacing_m, "force_n": self.force_n,
                "speed_m_s": self.speed_m_s, "along": self.along}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Follow:
        if data.get("kind", "follow") != "follow":
            raise ValueError(f"not a Follow record: kind {data.get('kind')!r}")
        return cls(**{key: data[key] for key in ("lines", "spacing_m", "force_n", "speed_m_s", "along") if key in data})


__all__ = ["ALONG", "Follow"]
