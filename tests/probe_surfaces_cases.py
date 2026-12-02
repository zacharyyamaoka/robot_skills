"""Scenes, fake robot copies and INDEPENDENT oracles for the probe_surfaces acceptance tests
(tests/test_probe_surfaces_plan.py, tests/test_probe_contacts.py). Frozen with them: the implementer never edits it.

Nothing here calls the code under test or its helpers (plan_probe_surfaces, tap_layout, touch_scene.faces_of /
observability / _segment_hits / _route, probe_contacts). The expected answers come from closed-form maths written here:

- `box_face`: a box face's plane (centre, outward normal, in-plane axes, half extents) from the element's pose and the
  box's dimensions.
- `clearance`: the Euclidean distance from points to an element's solid (boxes, cylinders, spheres, plane
  half-spaces), by the textbook point-to-box formula.
- `sample_polyline`: points every 2 mm along a polyline.

Units: m and rad. The scenes are made up for the tests (no rig has these dimensions).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

PROBE_RADIUS_M = 0.010
SEED_UNCERTAINTY_M = 0.020
PAD_M = PROBE_RADIUS_M + SEED_UNCERTAINTY_M      # the clearance every leg keeps: probe radius + seed uncertainty
DEFAULT_INSET_M = PROBE_RADIUS_M + SEED_UNCERTAINTY_M / 2     # the contract's default inset (as touch_scene)
BASE = (0.0, 0.0, 0.0)                           # where the arm reaches from in every scene here
REASONS = ("unreachable", "occluded", "in_collision", "outside_band")     # the contract's skip reasons
DOF = ("x", "y", "z", "roll", "pitch", "yaw")


# ── scenes ─────────────────────────────────────────────────────────────────────────────────────────────────────────


def box(element_id, center, size, rpy=(0.0, 0.0, 0.0)):
    """A one-box element: `size` (x, y, z) centred at `center`, rotated by roll-pitch-yaw."""
    from robot_msgs.geometry import Pose
    from robot_msgs.manipulation.collision_scene import CollisionElement
    from robot_msgs.shape import SolidPrimitive

    return CollisionElement(id=element_id, source="scene", pose=Pose.from_xyz_rpy(*center, *rpy),
                            primitives=(SolidPrimitive.box(*size),), primitive_poses=(Pose(),))


def cylinder(element_id, center, height, radius):
    from robot_msgs.geometry import Pose
    from robot_msgs.manipulation.collision_scene import CollisionElement
    from robot_msgs.shape import SolidPrimitive

    return CollisionElement(id=element_id, source="scene", pose=Pose.from_xyz_rpy(*center, 0.0, 0.0, 0.0),
                            primitives=(SolidPrimitive.cylinder(height, radius),), primitive_poses=(Pose(),))


def two_pads(element_id="frame", center=(0.55, -0.25, -0.20)):
    """One element with TWO box primitives: p0 at the element's origin, p1 a step 0.5 m along y and 0.10 m up."""
    from robot_msgs.geometry import Pose
    from robot_msgs.manipulation.collision_scene import CollisionElement
    from robot_msgs.shape import SolidPrimitive

    pad = SolidPrimitive.box(0.20, 0.20, 0.05)
    return CollisionElement(id=element_id, source="scene", pose=Pose.from_xyz_rpy(*center, 0.0, 0.0, 0.0),
                            primitives=(pad, pad), primitive_poses=(Pose(), Pose.from_xyz_rpy(0.0, 0.5, 0.10, 0, 0, 0)))


def floor(z=-0.50):
    """The floor as a Plane element: a half-space, solid below `z`."""
    from robot_msgs.geometry import Pose
    from robot_msgs.manipulation.collision_scene import CollisionElement
    from robot_msgs.shape import Plane

    return CollisionElement(id="floor", source="scene", planes=(Plane.from_point_normal((0, 0, z), (0, 0, 1)),),
                            plane_poses=(Pose(),))


def scene(*elements, name="probe-surfaces"):
    from robot_msgs.manipulation.collision_scene import CollisionScene

    return CollisionScene(name=name, elements=tuple(elements))


def table(rpy=(0.0, 0.0, 0.0)):
    """A table-like box in front of the arm: 0.40 (x) x 0.80 (y) x 0.05, its top 0.10 m below the base."""
    return box("table", (0.55, 0.0, -0.125), (0.40, 0.80, 0.05), rpy)


def plate():
    """A square plate, 0.40 x 0.40: nine taps on its top are unambiguously a 3 x 3 grid."""
    return box("plate", (0.55, 0.0, -0.125), (0.40, 0.40, 0.05))


def rail():
    """A narrow rail along y: its top is 0.03 m wide, narrower than twice the default inset (0.04 m)."""
    return box("rail", (0.50, 0.0, -0.10), (0.03, 0.80, 0.10))


def pipe():
    """A cylinder post in front of the arm (axis z): its side stations have no width."""
    return cylinder("pipe", (0.50, 0.0, 0.0), 0.60, 0.04)


CELL_START = (0.10, 0.0, -0.035)     # where the arm starts in the cell: in front of the near rail, at belt-top height


def cell():
    """A belt with two rails and a post (all boxes) on a floor plane. Every point of every probed face's inset
    rectangle is reachable, visible and collision-free, so the plan has exactly the taps asked for whatever the
    layout rule puts where:

        x: rail_near [0.22, 0.25] | belt [0.35, 0.75] | rail_far [0.88, 0.91] | post [1.04, 1.10]
        z: belt top -0.10, rail tops +0.10 (rails reach down to -0.15, so nothing passes under them), post top +0.05
    """
    return scene(floor(), box("belt", (0.55, 0.0, -0.125), (0.40, 0.80, 0.05)),
                 box("rail_near", (0.235, 0.0, -0.025), (0.03, 0.80, 0.25)),
                 box("rail_far", (0.895, 0.0, -0.025), (0.03, 0.80, 0.25)),
                 box("post", (1.07, 0.0, -0.05), (0.06, 0.06, 0.20)), name="cell")


def cell_surfaces():
    """Taps and one swipe, ordered so three moves have an element squarely between their ends (see the leg test)."""
    from robot_skills.skills.calibrate.probe_surfaces import Follow, Surface, Taps

    return (Surface("belt", "+z", Taps(9)), Surface("rail_far", "+z", Follow(lines=1)),
            Surface("rail_far", "-x", Taps(4)), Surface("post", "-x", Taps(3)), Surface("rail_near", "+z", Taps(3)))


CAGE = ("cage_floor", "cage_roof", "cage_west", "cage_east", "cage_south", "cage_north")


def cage(roof=True):
    """A block (`inner`) inside a closed box of six walls, and a block (`outer`) beside it. With the roof on, no path
    exists from one to the other; with the roof off, the only way in is up and over a wall (top at z = 0.22)."""
    walls = [box("cage_floor", (0.6, 0.0, -0.21), (0.44, 0.44, 0.02)),
             box("cage_west", (0.39, 0.0, 0.0), (0.02, 0.44, 0.44)), box("cage_east", (0.81, 0.0, 0.0), (0.02, 0.44, 0.44)),
             box("cage_south", (0.6, -0.21, 0.0), (0.44, 0.02, 0.44)), box("cage_north", (0.6, 0.21, 0.0), (0.44, 0.02, 0.44))]
    if roof:
        walls.append(box("cage_roof", (0.6, 0.0, 0.21), (0.44, 0.44, 0.02)))
    return scene(*walls, box("inner", (0.6, 0.0, -0.15), (0.10, 0.10, 0.10)),
                 box("outer", (0.6, 0.5, -0.15), (0.10, 0.10, 0.10)), name="cage" if roof else "open-cage")


# ── fake robot copies ──────────────────────────────────────────────────────────────────────────────────────────────


class ReachSphere:
    """touch_scene's robot-copy protocol: reaches every point within `radius` of BASE and raises past it. Its
    "joints" are the point itself, so the expected joints of any pose are known in closed form."""

    def __init__(self, radius=1.3):
        self.radius = radius

    def inverse_kinematics(self, xyz, seed=None):
        if math.dist(xyz, BASE) > self.radius:
            raise ValueError("out of reach")
        return {"x": float(xyz[0]), "y": float(xyz[1]), "z": float(xyz[2])}


class ProbeArm(ReachSphere):
    """A copy that ALSO has probe_joints: it holds the probe along the approach (its six "joints" are the point and
    the approach) and refuses any pose `refuse(xyz, approach)` is true for, as a 6-DOF copy whose links would meet the
    scene does. Every probe_joints call is recorded."""

    def __init__(self, radius=1.3, refuse=None):
        super().__init__(radius)
        self.refuse = refuse or (lambda xyz, approach: False)
        self.asked = []

    def probe_joints(self, xyz, approach, seed=None):
        self.asked.append((tuple(float(v) for v in xyz), tuple(float(v) for v in approach)))
        if math.dist(xyz, BASE) > self.radius or self.refuse(xyz, approach):
            raise ValueError("no configuration holds the probe there")
        return {"x": float(xyz[0]), "y": float(xyz[1]), "z": float(xyz[2]),
                "ax": float(approach[0]), "ay": float(approach[1]), "az": float(approach[2])}


# ── oracles (closed form, independent of the code under test) ──────────────────────────────────────────────────────


@dataclass(frozen=True)
class FacePlane:
    center: np.ndarray                       # scene frame
    normal: np.ndarray                       # outward unit normal
    axes: tuple[np.ndarray, np.ndarray]      # the two in-plane unit axes (the box's own)
    half: tuple[float, float]                # half extents along them

    @property
    def long(self) -> np.ndarray:
        return self.axes[0] if self.half[0] >= self.half[1] else self.axes[1]

    @property
    def short(self) -> np.ndarray:
        return self.axes[1] if self.half[0] >= self.half[1] else self.axes[0]

    def coordinates(self, point) -> tuple[float, float, float]:
        """(height off the plane along the normal, offset along axis 0, offset along axis 1) of a scene point."""
        offset = np.asarray(point, float) - self.center
        return float(offset @ self.normal), float(offset @ self.axes[0]), float(offset @ self.axes[1])

    def holds(self, point, inset: float, tolerance: float = 1e-9) -> bool:
        """Is the point ON the face plane and inside the face shrunk by `inset` (a face narrower than twice the inset
        shrinks to its centreline)?"""
        height, along0, along1 = self.coordinates(point)
        return (abs(height) <= tolerance and abs(along0) <= max(self.half[0] - inset, 0.0) + tolerance
                and abs(along1) <= max(self.half[1] - inset, 0.0) + tolerance)


def box_face(scene_, element_id: str, face: str) -> FacePlane:
    """The plane of a box face named `p<i>:<sign><axis>` ("p0:+z"), from the element pose and the box dimensions:
    frame = element pose x primitive pose; normal = sign x the frame's axis column; centre = origin + normal x half."""
    primitive, label = face.split(":")
    index = int(primitive[1:])
    element = scene_.element(element_id)
    frame = element.pose.to_matrix() @ element.primitive_poses[index].to_matrix()
    size = np.asarray(element.primitives[index].dimensions, float)
    axis = "xyz".index(label[1])
    normal = (1.0 if label[0] == "+" else -1.0) * frame[:3, axis]
    first, second = (a for a in range(3) if a != axis)
    return FacePlane(frame[:3, 3] + normal * size[axis] / 2, normal, (frame[:3, first], frame[:3, second]),
                     (float(size[first]) / 2, float(size[second]) / 2))


def clearance(scene_, element_id: str, points) -> np.ndarray:
    """The Euclidean distance from each point to the element's solid (0 inside it): the least over its shapes.
    Box: |max(|local| - half, 0)|. Cylinder (axis z): hypot of the radial and axial excess. Sphere: |local| - r.
    Plane: the signed distance along its normal (the solid is the half-space opposite the normal)."""
    from robot_msgs.shape import SolidPrimitive

    points = np.atleast_2d(np.asarray(points, float))
    element = scene_.element(element_id)
    base = element.pose.to_matrix()
    best = np.full(len(points), np.inf)
    for shape, place in zip(element.primitives, element.primitive_poses, strict=True):
        frame = base @ place.to_matrix()
        local = (points - frame[:3, 3]) @ frame[:3, :3]
        size = np.asarray(shape.dimensions, float)
        if shape.type == SolidPrimitive.BOX:
            distance = np.linalg.norm(np.maximum(np.abs(local) - size / 2, 0.0), axis=1)
        elif shape.type == SolidPrimitive.CYLINDER:
            height, radius = size
            distance = np.hypot(np.maximum(np.hypot(local[:, 0], local[:, 1]) - radius, 0.0),
                                np.maximum(np.abs(local[:, 2]) - height / 2, 0.0))
        elif shape.type == SolidPrimitive.SPHERE:
            distance = np.maximum(np.linalg.norm(local, axis=1) - size[0], 0.0)
        else:
            raise NotImplementedError(f"clearance oracle: shape type {shape.type}")
        best = np.minimum(best, distance)
    for plane, place in zip(element.planes, element.plane_poses, strict=True):
        frame = base @ place.to_matrix()
        local = (points - frame[:3, 3]) @ frame[:3, :3]
        coef = np.asarray(plane.coef, float)
        best = np.minimum(best, np.maximum((local @ coef[:3] + coef[3]) / np.linalg.norm(coef[:3]), 0.0))
    return best


def sample_polyline(points, step_m: float = 0.002) -> np.ndarray:
    """Points along the polyline, no two neighbours more than `step_m` apart, corners included."""
    points = [np.asarray(p, float) for p in points]
    if len(points) < 2:
        return np.asarray(points, float).reshape(-1, 3)
    pieces = []
    for a, b in zip(points, points[1:]):
        count = max(int(math.ceil(float(np.linalg.norm(b - a)) / step_m)), 1) + 1
        pieces.append(np.linspace(a, b, count))
    return np.vstack(pieces)


def least_clearance(scene_, points) -> tuple[float, str]:
    """(the smallest distance from the sampled polyline to any element, that element's id)."""
    samples = sample_polyline(points)
    least = {element_id: float(np.min(clearance(scene_, element_id, samples))) for element_id in scene_.ids}
    nearest = min(least, key=least.get)
    return least[nearest], nearest


def lifted_tops(plan, start_xyz_m=None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Where a leg arrives at and leaves from each probe: name -> (entry, exit), plus "start" when given.

    A tap: its lifted top = start - approach x travel (entry = exit; the contract's "lifted top").
    A swipe: the same lift above its ends — entry above `start_xyz_m`, exit above `end_xyz_m`, each
    normal x (standoff + radius + travel) off the nominal face. (The contract names lifted tops for taps only; this is
    the tap's lift applied to a swipe's two ends, and it is what these tests hold the planner to.)"""
    lift = plan.standoff_m + plan.probe_radius_m + plan.travel_m
    tops = {}
    for tap in plan.taps:
        top = np.asarray(tap.start_xyz_m) - np.asarray(tap.approach) * plan.travel_m
        tops[tap.name] = (top, top)
    for swipe in plan.swipes:
        normal = np.asarray(swipe.normal)
        tops[swipe.name] = (np.asarray(swipe.start_xyz_m) + normal * lift, np.asarray(swipe.end_xyz_m) + normal * lift)
    if start_xyz_m is not None:
        tops["start"] = (np.asarray(start_xyz_m, float),) * 2
    return tops


def leg_polyline(plan, leg, start_xyz_m=None, with_vias=True) -> list[np.ndarray]:
    """The polyline a leg flies: the previous probe's exit, the leg's vias, the next probe's entry."""
    tops = lifted_tops(plan, start_xyz_m)
    vias = [np.asarray(via, float) for via in leg.via] if with_vias else []
    return [tops[leg.frm][1], *vias, tops[leg.to][0]]


def element_of(plan, name: str) -> str:
    """The element a planned probe is on ("start" for the arm's start)."""
    for probe in (*plan.taps, *plan.swipes):
        if probe.name == name:
            return probe.element
    return name


# ── a plan written out by hand (no planner involved) ───────────────────────────────────────────────────────────────

HAND_JOINTS = ("j1", "j2", "j3")


def hand_built_plan(joints=True):
    """Three taps on a belt top, one on a tilted rail face, one swipe along a rail top: every field written by hand,
    so the types, tap_spec / swipe_specs and probe_contacts can be tested without plan_probe_surfaces."""
    from robot_skills.skills.calibrate.probe_surfaces import Follow, ProbeSurfacesPlan, ProbeSwipe, ProbeTap, Surface, Taps
    from robot_skills.skills.calibrate.touch_scene import Leg, SkippedFace

    off = 0.025 + PROBE_RADIUS_M             # standoff + radius: how far a start sits off its seed point

    def tap(index, element, face, seed, normal, via=(), q=None):
        start = tuple(s + n * off for s, n in zip(seed, normal))
        return ProbeTap(name=f"{element}/{face}/{index}", surface=f"{element}:{face}", element=element, face=face,
                        start_xyz_m=start, approach=tuple(-n for n in normal), seed_point_xyz_m=seed, normal=normal,
                        via_xyz_m=via, joints=q if joints else None)

    taps = (tap(0, "belt", "p0:+z", (0.45, -0.20, -0.10), (0.0, 0.0, 1.0), q=(0.10, -1.20, 1.50)),
            tap(1, "belt", "p0:+z", (0.65, -0.20, -0.10), (0.0, 0.0, 1.0), q=(0.30, -1.10, 1.40)),
            tap(2, "belt", "p0:+z", (0.55, 0.20, -0.10), (0.0, 0.0, 1.0), via=((0.60, 0.0, 0.05),), q=(-0.20, -1.15, 1.45)),
            tap(0, "rail", "p0:-x", (0.80, 0.10, 0.02), (-0.6, 0.0, 0.8), q=(0.12, -0.90, 1.10)))
    swipe = ProbeSwipe(name="rail/p0:+z/s0", surface="rail:p0:+z", element="rail", face="p0:+z",
                       start_xyz_m=(0.82, -0.30, 0.10), end_xyz_m=(0.82, 0.30, 0.10), normal=(0.0, 0.0, 1.0),
                       spacing_m=0.010, force_n=10.0, speed_m_s=0.05, via_xyz_m=((0.80, -0.30, 0.20),))
    names = [t.name for t in taps] + [swipe.name]
    legs = (Leg(names[0], names[1], True), Leg(names[1], names[2], True, "", ((0.60, 0.0, 0.05),)),
            Leg(names[2], names[3], True), Leg(names[3], names[4], True, "", ((0.80, -0.30, 0.20),)))
    return ProbeSurfacesPlan(
        surfaces=(Surface("belt", "+z", Taps(3)), Surface("rail", "-x", Taps(1)), Surface("rail", "+z", Follow(lines=1))),
        taps=taps, swipes=(swipe,), order=tuple(names),
        skipped=(SkippedFace("belt", "p0:-z", "occluded: the line from the arm's base passes through the object", 3),),
        unobserved={"belt": ("x", "y", "yaw"), "rail": ("y", "roll")}, legs=legs, probe_radius_m=PROBE_RADIUS_M,
        standoff_m=0.025, travel_m=0.030, max_travel_m=0.055, scene_digest="0123456789abcdef", frame_id="world",
        joint_names=HAND_JOINTS if joints else ())
