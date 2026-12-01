"""Adapt a recorded belt look to the planning frame."""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from robot_msgs.vision import Sighting


_SCHEMA = "bam-rack-twin/belt-look/1"
_CENTRE = "centre_arm_base_m"


def sighting_from_look(look: Mapping) -> Sighting:
    """Keep the recorded target order, arm-base geometry and named refusals.

    Older looks without ranked targets use the recorded item order. The stamp
    is the report's UTC timestamp in Unix seconds.
    """
    from robot_msgs.vision import Sighting

    if look.get("schema") != _SCHEMA:
        raise ValueError(f"expected a {_SCHEMA} recording")
    utc = look.get("utc")
    if not isinstance(utc, str):
        raise ValueError("belt look requires a timestamp with a UTC offset")
    stamp = datetime.fromisoformat(utc)
    if stamp.utcoffset() is None:
        raise ValueError("belt look requires a timestamp with a UTC offset")

    items = []
    refusals = []
    # WHY prefer targets even when empty: the donor can see items without
    # having a belt plane to rank them on. Those items have no ranked admission.
    group = "targets" if "targets" in look else "items"
    for rank, row in enumerate(_records(look.get(group), group), start=1):
        label = row.get("id", f"{group}[{rank}]")
        reasons = _records(row.get("refusals", ()), f"{label} refusals")
        centre = row.get(_CENTRE)
        if centre is None and any(reason.get("name") == "NO_GEOMETRY" for reason in reasons):
            # The donor lists this refusal without a point. Keep its identity
            # with the refusal so planners only receive items with geometry.
            refusals.extend(dict(reason) | {"target_id": label} for reason in reasons)
            continue
        # WHY trust only this key: the legacy centre_base_m name denotes the
        # camera-pose plane in this schema, which is distinct from base_link.
        if not isinstance(centre, (list, tuple)) or len(centre) != 3 or not all(
            isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
            for value in centre
        ):
            raise ValueError(f"{label} requires three finite coordinates in {_CENTRE}")
        items.append(row)
        refusals.extend(reasons)

    if (refused_kind := look.get("refused_kind")) is not None:
        refusals.append({"name": refused_kind, "why": look["refused"]})

    return Sighting(items=tuple(items), base_frame="base_link", stamp=stamp.timestamp(), refusals=tuple(refusals))


def _records(value, label: str) -> tuple[Mapping, ...]:
    if not isinstance(value, (list, tuple)) or any(not isinstance(row, Mapping) for row in value):
        raise ValueError(f"{label} must be a list of records")
    return tuple(value)


__all__ = ["sighting_from_look"]
