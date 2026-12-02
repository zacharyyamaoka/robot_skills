"""Routing the move between two probes: straight, else up and over, else touch_scene's sideways detour.

A move is clear when every straight piece of it keeps `clearance_m` (probe radius + seed uncertainty) from every
element of the scene, by touch_scene's own segment test (`_blocking`: a segment against each element's shapes grown
by the clearance, cylinders as their bounding boxes; conservative, never optimistic). No type lives here.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from robot_msgs.manipulation.collision_scene import CollisionScene
from robot_msgs.shape import SolidPrimitive

from ..touch_scene import _blocking, _route
from ._reach import can_reach

# WHY a micron: exactly at the height that clears a box the segment test compares equal numbers, and rounding decides.
# A micron above is clear every time and lifts the probe by nothing that matters.
SKIM_M = 1e-6


def route_leg(scene: CollisionScene, leave_m: np.ndarray, arrive_m: np.ndarray, clearance_m: float,
              robot: Any = None) -> tuple[tuple[np.ndarray, ...], str]:
    """The waypoints that take the probe from `leave_m` to `arrive_m` clear of the scene, and what blocks the move
    when nothing does: (vias, "") or ((), the element in the way).

    - straight when the straight move is clear (no vias);
    - else up and over: straight up from one end, level, straight down onto the other, at the lowest height that
      clears what is in the way (an end already above that height stays where it is);
    - else touch_scene's sideways detour (one via beside the obstacle, or both ends stepped sideways);
    - else nothing clears it.

    The order is the contract's (2026-12-02). Up is the scene's +z (touch_scene's convention). With a `robot`, every
    via must be within its reach (`inverse_kinematics`: a waypoint has no approach to hold)."""
    in_the_way = _blocking(scene, leave_m, arrive_m, clearance_m)
    if not in_the_way:
        return (), ""
    over = _up_and_over(scene, leave_m, arrive_m, clearance_m, in_the_way, robot)
    if over is not None:
        return over, ""
    around, still_in_the_way = _route(scene, leave_m, arrive_m, clearance_m, robot)
    return tuple(around), still_in_the_way


def _up_and_over(scene: CollisionScene, leave_m: np.ndarray, arrive_m: np.ndarray, clearance_m: float,
                 in_the_way: str, robot: Any) -> tuple[np.ndarray, ...] | None:
    """The vias of the lowest clear up-and-over move, or None when there is none (something overhangs an end, the
    obstacle has no top, or the robot cannot reach that high)."""
    level = max(float(leave_m[2]), float(arrive_m[2]))        # never below an end: each is clear where it is
    height = _clearing_height(scene, in_the_way, clearance_m)
    while height is not None:
        # each pass flies higher than the last, at the clearing height of one more element: it ends
        level = max(level, height)
        vias = tuple(np.array([end[0], end[1], level]) for end in (leave_m, arrive_m) if level > end[2])
        in_the_way = _first_in_the_way(scene, (leave_m, *vias, arrive_m), clearance_m)
        if not in_the_way:
            return vias if can_reach(robot, vias) else None
        height = _clearing_height(scene, in_the_way, clearance_m)
        if height is not None and height <= level:
            return None                   # it is in the way of a rise or the descent: going higher does not clear it
    return None


def _first_in_the_way(scene: CollisionScene, points_m: Sequence[np.ndarray], clearance_m: float) -> str:
    """The first element within `clearance_m` of the polyline through `points_m`, or "" when it is clear."""
    for start, end in zip(points_m, points_m[1:]):
        in_the_way = _blocking(scene, start, end, clearance_m)
        if in_the_way:
            return in_the_way
    return ""


def _clearing_height(scene: CollisionScene, element_id: str, clearance_m: float) -> float | None:
    """The lowest height (scene z) at which a level move anywhere over the element keeps `clearance_m` from it, as
    touch_scene's segment test measures the element (each solid as a box grown by the clearance and the element's
    margin; a cylinder as its bounding box). None when the element has a plane: a half-space has no top to go over.

    WHY this repeats touch_scene's box of each shape instead of calling it: `_segment_hits` only answers yes or no.
    If the two ever disagree the move is still checked with `_blocking` before it is used, so the cost is a missed
    up-and-over, never an unsafe one."""
    element = scene.element(element_id)
    if element.planes:
        return None
    tops = []
    for shape, frame in element.shapes():
        if not isinstance(shape, SolidPrimitive):
            continue                  # a mesh: touch_scene's test does not see it either
        dimensions = np.asarray(shape.dimensions, float)
        if shape.type == SolidPrimitive.BOX:
            half = dimensions / 2
        elif shape.type == SolidPrimitive.CYLINDER:
            half = np.array([dimensions[1], dimensions[1], dimensions[0] / 2])
        elif shape.type == SolidPrimitive.SPHERE:
            half = np.full(3, dimensions[0])
        else:
            half = np.full(3, float(np.max(dimensions)))
        # the highest corner of the grown box: its centre's height plus each grown half extent's share of up
        tops.append(float(frame[2, 3] + np.abs(frame[2, :3]) @ (half + clearance_m + element.margin)))
    return max(tops) + SKIM_M if tops else None
