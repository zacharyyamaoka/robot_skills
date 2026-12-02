"""The planner's geometry on ONE face: which faces a Surface names, and where its taps and slides land on a face.

A face is touch_scene's (`faces_of`): its centre, outward normal, two in-plane axes and the half extents along
them. No type lives here.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from robot_msgs.manipulation.collision_scene import CollisionScene

from ..touch_scene import _Face, faces_of
from ._values import UNIT_TOLERANCE
from .follow import Follow
from .layout import grid_layout, has_no_width, spread, tap_layout
from .surface import Surface
from .taps import Taps

EVERY_FACE = "*"


def faces_asked(scene: CollisionScene, surfaces: Sequence[Surface], side_faces: int,
                ) -> list[tuple[Surface, list[_Face]]]:
    """The faces each surface asks for, surfaces in the order given: `Surface.face` resolved against the element's
    faces. "+z" is primitive 0's ("p0:+z"), "p1:+x" names its primitive, "side@90" a cylinder's side station, "*"
    every face. Raises KeyError for an element the scene does not have, and for a face the element does not have
    (naming the faces it does have)."""
    asked: list[tuple[Surface, list[_Face]]] = []
    for surface in surfaces:
        if surface.element not in scene.ids:
            raise KeyError(f"plan_probe_surfaces: the scene has no element {surface.element!r}; "
                           f"it has {list(scene.ids)}")
        faces = faces_of(scene, surface.element, side_faces)
        names = [face.face for face in faces]
        if surface.face == EVERY_FACE:
            picked = faces
        else:
            wanted = surface.face if surface.face in names else f"p0:{surface.face}"
            picked = [face for face in faces if face.face == wanted]
        if not picked:
            # WHY an error and not a skip: a face that does not exist cannot be said to be unreachable or occluded
            raise KeyError(f"plan_probe_surfaces: element {surface.element!r} has no face {surface.face!r}; "
                           f"its faces: {names} (only boxes and cylinders have faces to probe)")
        asked.append((surface, picked))
    return asked


def nearest_face(faces: Sequence[_Face], from_m: np.ndarray, lift_m: float) -> int:
    """The index of the face whose centre, lifted `lift_m` off the face, is nearest `from_m` (the first of equals)."""
    return min(range(len(faces)),
               key=lambda index: float(np.linalg.norm(faces[index].center + faces[index].normal * lift_m - from_m)))


def is_side_station(face: _Face) -> bool:
    return "side@" in face.face


def faces_away(station: _Face, base: np.ndarray, arc_deg: float) -> bool:
    """Is this cylinder side station outside the `arc_deg` arc that faces the arm's base? The angle is measured
    around the cylinder's own axis (touch_scene measures it around scene z, the same thing for an upright post; a
    roller lying on its side has stations facing up and down as well)."""
    axis = station.axes[0]
    to_base = base - station.center
    around_axis = to_base - axis * float(axis @ to_base)
    distance = float(np.linalg.norm(around_axis))
    if distance == 0.0:
        return False                  # the base is on the cylinder's axis: every station faces it alike
    angle = math.degrees(math.acos(float(np.clip(station.normal @ around_axis / distance, -1.0, 1.0))))
    return angle > arc_deg / 2


def inset_half_extents(face: _Face, inset_m: float) -> tuple[float, float]:
    """The face's half extents after keeping `inset_m` from its edges. A face narrower than twice the inset keeps
    its centreline (0 across), never a negative size."""
    return max(face.half[0] - inset_m, 0.0), max(face.half[1] - inset_m, 0.0)


def tap_points(face: _Face, taps: Taps, inset_m: float) -> list[np.ndarray]:
    """Where `taps` lands on the face (scene frame), in walking order: `tap_layout` over the face after its inset,
    or the explicit grid: `rows` positions along the face's first axis (the one nearest up: heights on a post's
    side, as touch_scene's rows) by `cols` along the other."""
    half_u, half_v = inset_half_extents(face, inset_m)
    if taps.rows is None:
        layout = tap_layout(taps.count, half_u, half_v)
    else:
        layout = grid_layout(taps.rows, taps.cols, half_u, half_v)
    return [face.center + face.axes[0] * u + face.axes[1] * v for u, v in layout]


def swipe_lines(face: _Face, follow: Follow, inset_m: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """The (start, end) surface points of each slide `follow` asks for on the face, in walking order: `lines` slides
    along the face's long (or short) axis from inset to inset, spread edge to edge across the other axis, every
    other one run backwards so each starts beside where the last ended.

    A face with no width across the slides gets one, down its middle; a face with no length the way the slides were
    asked is slid along its centreline instead; a face with no length either way gets none (the caller says so)."""
    half = inset_half_extents(face, inset_m)
    long_axis = 0 if face.half[0] >= face.half[1] else 1
    along = long_axis if follow.along == "long" else 1 - long_axis
    if has_no_width(half[1 - along], half[along]):
        along = 1 - along
    across = 1 - along
    if 2 * half[along] <= UNIT_TOLERANCE:        # shorter than a ProbeSwipe can be
        return []
    stations = [0.0] if has_no_width(half[along], half[across]) else spread(half[across], follow.lines)
    lines = []
    for index, station in enumerate(stations):
        middle = face.center + face.axes[across] * station
        ends = (middle - face.axes[along] * half[along], middle + face.axes[along] * half[along])
        lines.append(ends if index % 2 == 0 else ends[::-1])
    return lines


def other_shapes(scene: CollisionScene, face: _Face) -> CollisionScene | None:
    """The element `face` is on WITHOUT the primitive that carries the face, as a scene of that one element; None when
    the element has no other shape. What a probe coming down on the face could meet first (an L's other leg)."""
    element = scene.element(face.element)
    if element.shape_count == 1:
        return None
    index = int(face.face.split(":", 1)[0].removeprefix("p"))        # "p<i>:<face>": the primitive's index
    rest = element.replace(primitives=element.primitives[:index] + element.primitives[index + 1:],
                           primitive_poses=element.primitive_poses[:index] + element.primitive_poses[index + 1:])
    return CollisionScene(elements=(rest,), header=scene.header)
