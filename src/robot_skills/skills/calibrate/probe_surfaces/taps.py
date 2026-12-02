"""Taps: the probe type "touching, N times"."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ._values import whole


@dataclass(frozen=True)
class Taps:
    """Touch a face `count` times, spread evenly over it (layout.tap_layout: 3 is a triangle, 9 a 3 x 3 grid, 16, 32
    … any n >= 1), or on an explicit `rows` x `cols` grid (then `count` is ignored).

    WHY (Zach, 2026-12-02): "select the probe type, whether touching (3x, 9x, 16x, 32x etc) or like continuous
    following". The count is the only thing the user picks; where the points land is the layout's rule."""

    count: int = 9
    rows: int | None = None
    cols: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "count", whole(self.count, "Taps.count"))
        if (self.rows is None) != (self.cols is None):
            raise ValueError(f"Taps: an explicit grid needs both rows and cols, got rows={self.rows!r} cols={self.cols!r}")
        if self.rows is not None:
            object.__setattr__(self, "rows", whole(self.rows, "Taps.rows"))
            object.__setattr__(self, "cols", whole(self.cols, "Taps.cols"))

    @property
    def points(self) -> int:
        """How many touches this asks for on one face: rows x cols when a grid is given, else count."""
        return self.count if self.rows is None else self.rows * self.cols

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "taps", "count": self.count, "rows": self.rows, "cols": self.cols}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Taps:
        if data.get("kind", "taps") != "taps":
            raise ValueError(f"not a Taps record: kind {data.get('kind')!r}")
        return cls(count=data.get("count", 9), rows=data.get("rows"), cols=data.get("cols"))


__all__ = ["Taps"]
