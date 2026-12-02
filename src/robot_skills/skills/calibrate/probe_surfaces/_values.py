"""The checks the probe_surfaces types share. No type lives here.

Every type validates where it is built and stores plain tuples of floats, so a record equals its own JSON round trip.

WHY a direction is refused, not re-normalised (2026-12-02): normalising is not exact in floating point, so a record
that normalised on every load would drift by one bit per round trip and `plan == from_dict(to_dict())` would stop
holding. A direction that is off unit length by more than `UNIT_TOLERANCE` is a mistake in the caller: say so.
"""

from __future__ import annotations

import math
import numbers
import re
from collections.abc import Sequence
from typing import Any

UNIT_TOLERANCE = 1e-6            # how far |direction| may be from 1, and how far two directions may differ
FACE = re.compile(r"^p\d+:.+$")  # touch_scene's face name: "p<primitive index>:<face>", e.g. "p0:+z", "p1:side@90"


def text(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{what} must be a non-empty string, got {value!r}")
    return value


def whole(value: Any, what: str, minimum: int = 1) -> int:
    """`value` as an int >= `minimum`; a float (even 9.0) or a bool is refused."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{what} must be a whole number, got {value!r}")
    if int(value) < minimum:
        raise ValueError(f"{what} must be >= {minimum}, got {value!r}")
    return int(value)


def number(value: Any, what: str, *, above: float | None = None, at_least: float | None = None) -> float:
    """`value` as a finite float, optionally > `above` or >= `at_least`."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{what} must be a number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{what} must be finite, got {value!r}")
    if above is not None and not out > above:
        raise ValueError(f"{what} must be > {above}, got {value!r}")
    if at_least is not None and not out >= at_least:
        raise ValueError(f"{what} must be >= {at_least}, got {value!r}")
    return out


def xyz(value: Any, what: str) -> tuple[float, float, float]:
    """Three finite floats as a tuple (a list from JSON, a numpy row and a tuple all come out equal)."""
    try:
        out = tuple(float(v) for v in value)
    except TypeError as error:
        raise ValueError(f"{what} must be three numbers, got {value!r}") from error
    if len(out) != 3 or not all(math.isfinite(v) for v in out):
        raise ValueError(f"{what} must be three finite numbers, got {value!r}")
    return out  # type: ignore[return-value]


def unit(value: Any, what: str) -> tuple[float, float, float]:
    """A direction of unit length, stored as given. Refused when it is not (see the module's WHY)."""
    out = xyz(value, what)
    length = math.sqrt(sum(v * v for v in out))
    if abs(length - 1.0) > UNIT_TOLERANCE:
        raise ValueError(f"{what} must be a unit vector, got {value!r} (length {length:.9f})")
    return out


def points(value: Any, what: str) -> tuple[tuple[float, float, float], ...]:
    return tuple(xyz(point, f"{what}[{index}]") for index, point in enumerate(value))


def joints(value: Any, what: str) -> tuple[float, ...] | None:
    """Joint angles (rad) as a tuple of floats, or None when no robot was asked."""
    if value is None:
        return None
    out = tuple(number(v, f"{what}[{index}]") for index, v in enumerate(value))
    if not out:
        raise ValueError(f"{what} must hold at least one joint angle, or be None")
    return out


def names(value: Any, what: str) -> tuple[str, ...]:
    if isinstance(value, str):
        raise ValueError(f"{what} must be a sequence of names, got the single string {value!r}")
    return tuple(text(name, f"{what}[{index}]") for index, name in enumerate(value))


def face_key(surface: str, element: str, face: str, what: str) -> None:
    """A probe's `face` is touch_scene's `p<i>:<face>` and its `surface` is `<element>:<face>`: the one key the planner,
    the contacts and the fits all name a face by."""
    if not FACE.match(face):
        raise ValueError(f"{what}.face must be 'p<primitive index>:<face>' (e.g. 'p0:+z'), got {face!r}")
    if surface != f"{element}:{face}":
        raise ValueError(f"{what}.surface must be '<element>:<face>' = {element + ':' + face!r}, got {surface!r}")


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(float(x) * float(y) for x, y in zip(a, b, strict=True))
