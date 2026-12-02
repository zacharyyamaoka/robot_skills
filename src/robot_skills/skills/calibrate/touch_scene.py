"""Touch the collision scene: plan perpendicular touch-offs on the faces of a CollisionScene's objects, then turn the
controller's calls into touched points (and free-space evidence) for a pose fit.

    plan = plan_touch_scene(scene, ("post_a", "post_b"), probe_radius_m=0.010, rd=copy, base_xyz_m=(0, 0, 0.163))
    plan.skipped, plan.unobserved                       # what cannot be touched, and which pose DOF nothing constrains
    controller = run_touch_off(hw, copy, plan.spec(**guard))        # touch_off's guarded press, unchanged
    result = touch_scene_result(plan, controller.calls)            # contact centres per face + free-space segments
    # sim2real.fit.scene_objects.fit_scene_objects(scene, result.points) -> the scene with corrected poses

WHY (Zach, 2026-12-01): the collision scene is what we know is around the robot, so the robot can move fast without
hitting it. Cameras fill it from depth; the robot itself is a second sensor: moving through space proves it free, a
touch proves a hard surface. The belt touch-off already located the conveyor; this plans the same guarded touch on any
object of the scene so its seeded pose can be refit to where the surfaces really are.

WHY perpendicular (Zach: "approaches each post surface perpendicular to it"): along the face's seeded normal the
measured travel is a direct reading of the face's offset along that normal, the reaction force lies on the approach
line, so the trip reads it at full strength through the watched drives, and the probe does not slide along the surface.
A face whose true pose is a few degrees off still meets the probe sphere at its centre's offset of probe_radius along
the TRUE normal, so the fit models the sphere centre against the face offset by the radius: no tilt bias.

What a plan cannot see, it says (the brief: "say so instead of faking it"): faces skipped as unreachable (IK),
occluded (the line from the arm's base to the touch start passes through the object itself: the back of a post),
in collision (the approach meets another object), and the object pose DOF that no planned touch constrains (a post
touched only on its sides says nothing about its height: z is reported unobserved, never fitted).

Pure: robot_msgs types in, a TouchOffSpec out; the robot copy `rd` (inverse_kinematics(xyz, seed=...) -> joint mapping,
raising when unreachable) is optional and only asked at planning time. Not checked here: the arm's own links against the
scene (a full planner's job; a sphere probe at the tool is what the touch models).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from robot_msgs.manipulation.collision_scene import CollisionScene
from robot_msgs.shape import SolidPrimitive

from .touch_off import Touch, TouchOffSpec

SCHEMA = "bam-touch-scene/1"
DOF = ("x", "y", "z", "roll", "pitch", "yaw")   # scene-frame translation, then rotation about scene x, y, z at the origin


@dataclass(frozen=True)
class TouchTarget:
    """What one planned touch aims at: the element, its face (`p<i>:<face>`, face one of +x -x +y -y +z -z for a box,
    `side@<deg>` / +z / -z for a cylinder, in the primitive's own frame), the seeded outward normal and surface point
    (scene frame), and the probe sphere's radius. The touch's start is `seed_point + normal * (standoff + radius)`."""

    touch: str
    element: str
    face: str
    normal: tuple[float, float, float]
    seed_point: tuple[float, float, float]
    probe_radius_m: float


@dataclass(frozen=True)
class SkippedFace:
    element: str
    face: str
    reason: str             # unreachable | occluded | in_collision | outside_band, with the detail after a colon
    points: int = 0         # candidate points dropped


@dataclass(frozen=True)
class Leg:
    """The move between two touches' lifted tops (and from the arm's start to the first): clear of every object?"""

    frm: str
    to: str
    clear: bool
    blocked_by: str = ""
    via: tuple[tuple[float, float, float], ...] = ()


@dataclass(frozen=True)
class TouchScenePlan:
    touches: tuple[Touch, ...]
    targets: tuple[TouchTarget, ...]
    skipped: tuple[SkippedFace, ...]
    unobserved: Mapping[str, tuple[str, ...]]
    legs: tuple[Leg, ...]
    standoff_m: float
    travel_m: float
    max_travel_m: float
    scene_digest: str
    frame_id: str = "world"

    @property
    def ok(self) -> bool:
        return bool(self.touches) and all(leg.clear for leg in self.legs)

    def spec(self, **guard: Any) -> TouchOffSpec:
        """The TouchOffSpec that runs this plan: the touches, the plan's lift (`travel_z_m`) and miss distance
        (`max_travel_m`), and the caller's guard (stop_residual_nm, safety, speeds, samples ...; the arm's values)."""
        guard.setdefault("travel_z_m", self.travel_m)
        guard.setdefault("max_travel_m", self.max_travel_m)
        guard.setdefault("name", "touch-scene")
        return TouchOffSpec(touches=self.touches, **guard)

    def target(self, touch: str) -> TouchTarget:
        for t in self.targets:
            if t.touch == touch:
                return t
        raise KeyError(touch)

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict

        return {"schema": SCHEMA, "frame_id": self.frame_id, "scene_digest": self.scene_digest,
                "standoff_m": self.standoff_m, "travel_m": self.travel_m, "max_travel_m": self.max_travel_m,
                "touches": [asdict(t) for t in self.touches], "targets": [asdict(t) for t in self.targets],
                "skipped": [asdict(s) for s in self.skipped], "unobserved": {k: list(v) for k, v in self.unobserved.items()},
                "legs": [asdict(leg) for leg in self.legs]}


# ── geometry ───────────────────────────────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class _Face:
    element: str
    face: str
    normal: np.ndarray       # outward, scene frame
    center: np.ndarray       # scene frame
    axes: tuple[np.ndarray, np.ndarray]     # in-plane unit axes (rows axis first: the one nearest the scene's up)
    half: tuple[float, float]               # half extents along them (a cylinder side: along the axis, then 0)


def faces_of(scene: CollisionScene, element_id: str, side_faces: int = 8) -> list[_Face]:
    """The touchable faces of one element: a box's six, a cylinder's two caps and `side_faces` side stations."""
    element = scene.element(element_id)
    out: list[_Face] = []
    for index, (shape, frame) in enumerate(element.shapes()):
        if not isinstance(shape, SolidPrimitive):
            continue                  # meshes and planes: not planned (yet)
        R, t = frame[:3, :3], frame[:3, 3]
        if shape.type == SolidPrimitive.BOX:
            half = np.asarray(shape.dimensions, float) / 2.0
            for axis in range(3):
                for sign, label in ((1.0, "+"), (-1.0, "-")):
                    n = sign * R[:, axis]
                    others = [a for a in range(3) if a != axis]
                    # rows run along the in-plane axis nearest the scene's up (heights on a post's side)
                    others.sort(key=lambda a: -abs(R[2, a]))
                    out.append(_Face(element_id, f"p{index}:{label}{'xyz'[axis]}", n, t + n * half[axis],
                                     (R[:, others[0]], R[:, others[1]]), (half[others[0]], half[others[1]])))
        elif shape.type == SolidPrimitive.CYLINDER:
            height, radius = (float(v) for v in shape.dimensions)
            for sign, label in ((1.0, "+z"), (-1.0, "-z")):
                n = sign * R[:, 2]
                out.append(_Face(element_id, f"p{index}:{label}", n, t + n * height / 2, (R[:, 0], R[:, 1]),
                                 (radius / math.sqrt(2), radius / math.sqrt(2))))
            for k in range(side_faces):
                az = 360.0 * k / side_faces
                n = R @ np.array([math.cos(math.radians(az)), math.sin(math.radians(az)), 0.0])
                tangent = np.cross(R[:, 2], n)
                out.append(_Face(element_id, f"p{index}:side@{az:g}", n, t + n * radius, (R[:, 2], tangent),
                                 (height / 2, 0.0)))
    return out


def _segment_hits_box(a, b, frame, half, pad) -> bool:
    """Does the segment a-b come within `pad` of the box (slab test on the box grown by pad; conservative)?"""
    inv = np.linalg.inv(frame)
    pa, pb = inv[:3, :3] @ a + inv[:3, 3], inv[:3, :3] @ b + inv[:3, 3]
    h = np.asarray(half, float) + pad
    d = pb - pa
    lo, hi = 0.0, 1.0
    for i in range(3):
        if abs(d[i]) < 1e-15:
            if abs(pa[i]) > h[i]:
                return False
            continue
        t1, t2 = (-h[i] - pa[i]) / d[i], (h[i] - pa[i]) / d[i]
        lo, hi = max(lo, min(t1, t2)), min(hi, max(t1, t2))
        if lo > hi:
            return False
    return True


def _segment_hits(scene: CollisionScene, element_id: str, a, b, pad: float) -> bool:
    from robot_msgs.shape import Plane

    for shape, frame in scene.element(element_id).shapes():
        if isinstance(shape, Plane):
            # a half-space, solid opposite its normal (CollisionScene's rule): the segment is near it when an end is
            inv = np.linalg.inv(frame)
            ends = np.array([inv[:3, :3] @ np.asarray(p, float) + inv[:3, 3] for p in (a, b)])
            if float(np.min(shape.distance(ends))) < pad + scene.element(element_id).margin:
                return True
            continue
        if not isinstance(shape, SolidPrimitive):
            continue
        dims = np.asarray(shape.dimensions, float)
        if shape.type == SolidPrimitive.BOX:
            half = dims / 2
        elif shape.type == SolidPrimitive.CYLINDER:
            half = np.array([dims[1], dims[1], dims[0] / 2])     # its bounding box: conservative
        elif shape.type == SolidPrimitive.SPHERE:
            half = np.array([dims[0]] * 3)
        else:
            half = np.full(3, float(np.max(dims)))
        if _segment_hits_box(np.asarray(a, float), np.asarray(b, float), frame, half, pad + scene.element(element_id).margin):
            return True
    return False


def observability(normals: Sequence[Sequence[float]], points: Sequence[Sequence[float]], origin: Sequence[float],
                  length_m: float, tolerance: float = 1e-3) -> tuple[str, ...]:
    """The pose DOF (DOF names) that point-on-face touches with these outward normals at these points leave free: each
    row is d(distance)/d(pose) = [n, (p - origin) x n] (rotations scaled by `length_m`), and a DOF is unobserved when the
    Jacobian's null space holds most of it."""
    if not len(normals):
        return DOF
    n = np.asarray(normals, float)
    p = np.asarray(points, float) - np.asarray(origin, float)
    J = np.hstack([n, np.cross(p, n) / length_m])
    _, s, vt = np.linalg.svd(J, full_matrices=True)
    rank = int(np.sum(s > tolerance * max(s[0], 1e-300)))
    null = vt[rank:]
    if not len(null):
        return ()
    weight = np.sum(null ** 2, axis=0)            # how much of each DOF lies in the null space (0..1)
    return tuple(name for name, w in zip(DOF, weight, strict=True) if w > 0.5)


# ── the planner ────────────────────────────────────────────────────────────────────────────────────────────────────


def plan_touch_scene(scene: CollisionScene, element_ids: Sequence[str], *, probe_radius_m: float,
                     seed_uncertainty_m: float = 0.020, standoff_m: float | None = None, travel_m: float = 0.030,
                     rows: int = 2, cols: int = 2, inset_m: float | None = None,
                     height_band_m: tuple[float, float] | None = None, base_xyz_m: Sequence[float] = (0.0, 0.0, 0.0),
                     rd=None, start_xyz_m: Sequence[float] | None = None, side_faces: int = 8,
                     cylinder_arc_deg: float = 100.0) -> TouchScenePlan:
    """Plan perpendicular touches on the faces of `element_ids`.

    - `seed_uncertainty_m`: how far the seeded faces may be from the true ones. The touch starts `standoff_m` (default
      uncertainty + 5 mm) off the seeded face, so a face up to that much nearer is still met from free air, and misses
      only past `standoff + uncertainty + 10 mm` of travel.
    - `rows` x `cols` points per face, inset `inset_m` from its edges (default probe radius + half the uncertainty, so a
      seed that is off sideways still lands on the face); rows run along the face's axis nearest up (heights on a post),
      inside `height_band_m` (scene z) on the side faces when given (caps are judged by reach and clearance alone).
    - `travel_m`: the lift back off the start between touches (the controller's travel_z_m); the leg between two lifted
      tops is checked against every object grown by the probe radius plus the uncertainty.
    - `rd`: a robot copy whose inverse_kinematics raises when a point is out of reach; asked for the lifted top, the
      start and the far end of each touch. `base_xyz_m`: where the arm reaches from (the occlusion line's origin).
    - Cylinders: side stations within `cylinder_arc_deg` / 2 of facing the base.
    """
    if probe_radius_m <= 0:
        raise ValueError("probe_radius_m must be > 0 (the sphere the touch presses with)")
    ids = tuple(element_ids)
    missing = sorted(set(ids) - set(scene.ids))
    if missing:
        raise KeyError(f"plan_touch_scene: the scene has no elements {missing}")
    standoff = seed_uncertainty_m + 0.005 if standoff_m is None else float(standoff_m)
    if standoff <= seed_uncertainty_m:
        # WHY refuse: a start closer than the face may be would begin inside the object
        raise ValueError(f"standoff {standoff} m must exceed the seed uncertainty {seed_uncertainty_m} m")
    inset = probe_radius_m + seed_uncertainty_m / 2 if inset_m is None else float(inset_m)
    max_travel = standoff + seed_uncertainty_m + 0.010
    pad = probe_radius_m + seed_uncertainty_m
    base = np.asarray(base_xyz_m, float)

    touches: list[Touch] = []
    targets: list[TouchTarget] = []
    skipped: list[SkippedFace] = []
    unobserved: dict[str, tuple[str, ...]] = {}
    pending: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, str]] = []   # name, lifted top, start, direction, element
    seed_q = None
    for element_id in ids:
        element = scene.element(element_id)
        origin = element.pose.to_matrix()[:3, 3]
        faces = faces_of(scene, element_id, side_faces)
        size = max((float(np.max(np.asarray(s.dimensions, float))) for s, _ in element.shapes()
                    if isinstance(s, SolidPrimitive)), default=0.1)
        chosen: list[tuple[_Face, list[np.ndarray]]] = []
        for face in faces:
            if "side@" in face.face:
                to_base = base - face.center
                to_base[2] = 0.0
                if np.linalg.norm(to_base) > 0 and math.degrees(math.acos(np.clip(
                        np.dot(face.normal, to_base / np.linalg.norm(to_base)), -1, 1))) > cylinder_arc_deg / 2:
                    skipped.append(SkippedFace(element_id, face.face, "occluded: faces away from the arm's base"))
                    continue
            points = _face_points(face, rows, cols, inset, height_band_m)
            if not points:
                skipped.append(SkippedFace(element_id, face.face, "outside_band: no point of the face lies in the "
                                           "height band after the inset"))
                continue
            kept, reasons = [], []
            for p in points:
                start = p + face.normal * (standoff + probe_radius_m)
                top = start + face.normal * travel_m
                far = start - face.normal * max_travel
                reason = None
                if rd is not None:
                    reason = _unreachable(rd, (top, start, far), seed_q)
                    if reason is None:
                        seed_q = rd.inverse_kinematics(tuple(float(v) for v in start), seed=seed_q)
                # occluded: the arm reaches from its base; a start behind the object (its back face) is reached through it
                if reason is None and _segment_hits(scene, element_id, base, start, 0.0):
                    reason = "occluded: the line from the arm's base passes through the object"
                if reason is None:
                    for other in scene.ids:
                        if other != element_id and _segment_hits(scene, other, top, p, pad):
                            reason = f"in_collision: the approach meets {other}"
                            break
                if reason is None:
                    kept.append(p)
                else:
                    reasons.append(reason)
            if reasons:
                kinds = sorted(set(reasons))
                skipped.append(SkippedFace(element_id, face.face, "; ".join(kinds), len(reasons)))
            if kept:
                chosen.append((face, kept))
        # walk around the object: faces by the azimuth of their normal seen from the base, rows bottom-up; the walk
        # runs whichever way starts nearer to where the arm will be (the last top, or its start)
        ref = math.atan2(origin[1] - base[1], origin[0] - base[0])
        chosen.sort(key=lambda fk: ((math.atan2(fk[0].normal[1], fk[0].normal[0]) - ref) % (2 * math.pi),
                                    fk[0].normal[2]))
        entries = [(face, p) for face, kept in chosen for p in kept]
        here = pending[-1][1] if pending else (None if start_xyz_m is None else np.asarray(start_xyz_m, float))
        if here is not None and len(entries) > 1:
            def top(entry):
                return entry[1] + entry[0].normal * (standoff + probe_radius_m + travel_m)
            if np.linalg.norm(top(entries[-1]) - here) < np.linalg.norm(top(entries[0]) - here):
                entries.reverse()
        normals, at = [], []
        for face, p in entries:
            name = f"{element_id}/{face.face}/{len([t for t in targets if t.element == element_id])}"
            start = p + face.normal * (standoff + probe_radius_m)
            pending.append((name, start + face.normal * travel_m, start, -face.normal, element_id))
            targets.append(TouchTarget(name, element_id, face.face, tuple(float(v) for v in face.normal),
                                       tuple(float(v) for v in p), float(probe_radius_m)))
            normals.append(face.normal)
            at.append(p)
        unobserved[element_id] = observability(normals, at, origin, max(size / 2, 0.05))

    # the legs between lifted tops (from the arm's start), each routed around what it would cut through
    legs: list[Leg] = []
    here_name, here = ("start", np.asarray(start_xyz_m, float)) if start_xyz_m is not None else (None, None)
    for name, top, start, direction, element_id in pending:
        vias: tuple[np.ndarray, ...] = ()
        if here is not None:
            vias, blocked = _route(scene, here, top, pad, rd)
            legs.append(Leg(here_name, name, not blocked, blocked, tuple(tuple(float(x) for x in v) for v in vias)))
        touches.append(Touch(name, tuple(float(v) for v in start), tuple(float(v) for v in direction), surface=element_id,
                             via_xyz_m=tuple(tuple(float(x) for x in v) for v in vias)))
        here_name, here = name, top
    return TouchScenePlan(tuple(touches), tuple(targets), tuple(skipped), unobserved, tuple(legs), standoff, travel_m,
                          max_travel, scene.digest(), scene.header.frame_id)


def _face_points(face: _Face, rows: int, cols: int, inset: float, band) -> list[np.ndarray]:
    def spread(half, count):
        span = half - inset
        if span < 0:
            return []
        if count <= 1 or span == 0:
            return [0.0]
        return list(np.linspace(-span, span, count))

    out = []
    up, across = face.axes
    for r in spread(face.half[0], rows):
        for c in spread(face.half[1], cols) if face.half[1] > 0 else [0.0]:
            p = face.center + up * r + across * c
            if band is not None and abs(face.normal[2]) < 0.5 and not (band[0] <= p[2] <= band[1]):
                continue
            out.append(p)
    if band is not None and abs(face.normal[2]) < 0.5 and not out and face.half[0] > inset:
        # a tall face crossing the band with every grid row outside it: put the rows inside the band instead
        lo, hi = band
        for z in np.linspace(lo, hi, max(rows, 1)) if rows > 1 else [(lo + hi) / 2]:
            if abs(up[2]) < 1e-9:
                break
            r = (z - face.center[2]) / up[2]
            if abs(r) <= face.half[0] - inset:
                for c in spread(face.half[1], cols) if face.half[1] > 0 else [0.0]:
                    out.append(face.center + up * r + across * c)
    return out


def _unreachable(rd, points, seed) -> str | None:
    """None when `rd` reaches every point (seeded from the last reached, then from its default), else why not."""
    for xyz in points:
        target = tuple(float(v) for v in xyz)
        try:
            seed = rd.inverse_kinematics(target, seed=seed)
        except Exception:  # noqa: BLE001  (a copy's IK raises its own type)
            try:
                seed = rd.inverse_kinematics(target, seed=None)
            except Exception as exc:  # noqa: BLE001
                return f"unreachable: no IK solution ({type(exc).__name__})"
    return None


def _blocking(scene, a, b, pad) -> str:
    return next((e for e in scene.ids if _segment_hits(scene, e, a, b, pad)), "")


def _route(scene, a, b, pad, rd=None) -> tuple[tuple[np.ndarray, ...], str]:
    """Vias taking the leg a -> b around what it cuts through: none when the straight leg is clear; else the shortest
    clear detour among one via beside the blocking object (out from it, either side of the leg) or two vias (both ends
    stepped sideways), each via reachable by `rd`. Returns (vias, the blocker when no detour is clear)."""
    blocked = _blocking(scene, a, b, pad)
    if not blocked:
        return (), ""
    element = scene.element(blocked)
    center = element.pose.to_matrix()[:3, 3]
    radius = max((float(np.linalg.norm(np.asarray(s.dimensions, float)[:2])) / 2 for s, _ in element.shapes()
                  if isinstance(s, SolidPrimitive) and s.type == SolidPrimitive.BOX), default=0.05) + pad
    mid = (a + b) / 2
    out = _flat_unit(mid - center)
    perp = _flat_unit(np.cross([0.0, 0.0, 1.0], b - a))
    candidates = []
    for direction in (out, -out, perp, -perp):
        if not np.any(direction):
            continue
        for k in np.linspace(1.2, 6.0, 25):
            candidates.append((np.array([center[0], center[1], mid[2]]) + direction * radius * k,))
    for direction in (perp, -perp):
        for d in np.linspace(radius, 6 * radius, 26):
            candidates.append((a + direction * d, b + direction * d))

    def length(points):
        chain = [a, *points, b]
        return sum(float(np.linalg.norm(q - p)) for p, q in zip(chain, chain[1:]))

    for points in sorted(candidates, key=length):
        chain = [a, *points, b]
        if any(_blocking(scene, p, q, pad) for p, q in zip(chain, chain[1:])):
            continue
        if rd is not None:
            try:
                for p in points:
                    rd.inverse_kinematics(tuple(float(v) for v in p))
            except Exception:  # noqa: BLE001  (a copy's IK raises its own type)
                continue
        return points, ""
    return (), blocked


def _flat_unit(v) -> np.ndarray:
    v = np.array([v[0], v[1], 0.0], float)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


# ── the result ─────────────────────────────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class TouchedPoint:
    """One touch's reading: the probe sphere's centre at contact (scene frame) on the face it was planned for, and the
    surface point it implies (centre + radius along the approach). The fit uses the centre against the face grown by
    the radius."""

    touch: str
    element: str
    face: str
    center_xyz_m: tuple[float, float, float]
    surface_xyz_m: tuple[float, float, float]
    probe_radius_m: float
    sigma_m: float | None = None
    spread_m: float | None = None
    samples: int = 0


@dataclass(frozen=True)
class FreeSegment:
    """Space the probe sphere swept without contact: from `a` to `b` (scene frame), radius `radius_m`. A miss sweeps
    its whole travel: the face is not within it."""

    touch: str
    a: tuple[float, float, float]
    b: tuple[float, float, float]
    radius_m: float
    kind: str         # approach (start -> contact) | miss (start -> end of travel)


@dataclass(frozen=True)
class TouchSceneResult:
    points: tuple[TouchedPoint, ...]
    free: tuple[FreeSegment, ...]
    missed: tuple[str, ...]
    failed: Mapping[str, str] = field(default_factory=dict)      # touch -> what stopped it (safety, press_timeout ...)
    aborted: bool = False

    def for_fit(self) -> list[dict[str, Any]]:
        """The points as plain records (sim2real.fit.scene_objects reads these keys; it never imports robot_skills)."""
        return [{"touch": p.touch, "element": p.element, "face": p.face, "center_xyz_m": list(p.center_xyz_m),
                 "probe_radius_m": p.probe_radius_m, "sigma_m": p.sigma_m} for p in self.points]


def touch_scene_result(plan: TouchScenePlan, calls: Sequence[Mapping[str, Any]],
                       events: Sequence[Mapping[str, Any]] = ()) -> TouchSceneResult:
    """TouchOffController.calls (one per touch run) -> touched points, free-space segments, misses and failures."""
    points, free, missed, failed = [], [], [], {}
    seen = set()
    for call in calls:
        name = call["name"]
        seen.add(name)
        target = plan.target(name)
        start = np.asarray(call["start_xyz_m"], float)
        direction = np.asarray(call["direction"], float)
        stopped = call["out"]["stopped_by"]
        contact = call.get("contact_s_m")
        if contact is not None:
            center = start + direction * float(contact)
            surface = center + direction * target.probe_radius_m
            sigmas = [t.get("contact_sigma_m") for t in call["out"]["traces"] if t.get("contact_sigma_m") is not None]
            points.append(TouchedPoint(name, target.element, target.face, tuple(map(float, center)),
                                       tuple(map(float, surface)), target.probe_radius_m,
                                       float(np.median(sigmas)) if sigmas else None, call.get("spread_m"),
                                       int(call.get("samples", 0))))
            free.append(FreeSegment(name, tuple(map(float, start - direction * plan.travel_m)),
                                    tuple(map(float, center)), target.probe_radius_m, "approach"))
        elif stopped == "travel":
            missed.append(name)
            free.append(FreeSegment(name, tuple(map(float, start - direction * plan.travel_m)),
                                    tuple(map(float, start + direction * float(call["max_travel_m"]))),
                                    target.probe_radius_m, "miss"))
        else:
            failed[name] = str(stopped)
    aborted = any(e.get("kind") in ("abort", "safety_trip") for e in events)
    for t in plan.touches:
        if t.name not in seen:
            failed.setdefault(t.name, "not run")
    return TouchSceneResult(tuple(points), tuple(free), tuple(missed), failed, aborted)


def scene_id(scene: CollisionScene) -> str:
    """The identity a verified scene is recorded under (tasks.bringup.collision_scene_is_verified): name@digest."""
    return f"{scene.name or 'scene'}@{scene.digest()}"


def scene_verifier(scene: CollisionScene, ok: bool):
    """A deployment's `verify_collision_scene(scene_id) -> bool` backed by a touch: True for exactly the touched (refit)
    scene's id (`scene_id(scene)`) when its fit was ok, False for any other revision. The VerifyCollisionScene leaf then
    records it and tasks.bringup.collision_scene_is_verified answers for it."""
    touched = scene_id(scene)

    def verify_collision_scene(candidate: str) -> bool:
        return bool(ok) and candidate == touched

    return verify_collision_scene


__all__ = ["DOF", "SCHEMA", "FreeSegment", "Leg", "SkippedFace", "TouchScenePlan", "TouchSceneResult", "TouchTarget",
           "TouchedPoint", "faces_of", "observability", "plan_touch_scene", "scene_id", "scene_verifier",
           "touch_scene_result"]

