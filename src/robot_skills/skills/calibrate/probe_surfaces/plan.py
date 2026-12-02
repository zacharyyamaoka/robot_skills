"""ProbeSurfacesPlan and plan_probe_surfaces: stage 1 of probing surfaces, PLAN.

    plan = plan_probe_surfaces(scene, (Surface("belt", "+z", Taps(9)), Surface("rail_far", "-x", Follow(lines=2))),
                               probe_radius_m=0.010, robot=copy)
    plan.poses()                      # "what are all the poses you are gonna go to"
    plan.skipped, plan.unobserved     # what cannot be probed and why; the pose DOF nothing planned constrains
    run_touch_off(hw, copy, plan.tap_spec(**guard))        # stage 2 is the caller's: running is never the skill's job

WHY three stages (Zach, 2026-12-02, "General solution for probing surfaces"): "we want it to be quite pure and
functional … We have a robot we have a scene. You can then select like any surfaces in the scene. Then you can kinda
select the probe type … Stages: 1. Plan — what are all the poses you are gonna go to. 2. Execute — actually doing it.
3. Fitting — once you had the data what are you going to do now." This module is stage 1 and nothing else: robot_msgs
types in, a plan out, no backend imported (tests/purity.py).

It grows from touch_scene.py, which stays as it is: the faces (`faces_of`), what a plan cannot see (`SkippedFace`,
`observability`) and the routed moves between probes (`Leg`) are touch_scene's, reused by import.

The planner's parts, one private module each: `_faces` (which faces a Surface names, where taps and slides land on
one), `_planning` (which of those can be made, and why the others cannot), `_reach` (asking the caller's copy of the
arm), `_legs` (the moves between probes). `plan_probe_surfaces` below is only their order.
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from ..touch_scene import DOF, Leg, SkippedFace, observability
from ._faces import faces_asked, nearest_face
from ._legs import route_leg
from ._planning import Planned, Setup, plan_face, points_asked, tops
from ._reach import in_order, joint_order
from ._values import names, number, points, text, whole, xyz
from .probe_swipe import ProbeSwipe
from .probe_tap import ProbeTap
from .surface import Surface

if TYPE_CHECKING:
    from robot_msgs.geometry import Pose
    from robot_msgs.manipulation.collision_scene import CollisionElement, CollisionScene

    from ...contact.follow_surface import FollowSurfaceSpec
    from ..touch_off import TouchOffSpec

PLAN_SCHEMA = "bam-probe-surfaces-plan/1"
START = "start"          # `Leg.frm` of the move from the arm's start position (start_xyz_m) to the first probe

# touch_scene's two margins, kept so a plan made here starts and misses where one made there does
STANDOFF_MARGIN_M = 0.005    # the default standoff: this much further off the face than the face may be wrong by
MISS_MARGIN_M = 0.010        # a tap gives up this far past the farthest the face can be (standoff + uncertainty)


@dataclass(frozen=True)
class ProbeSurfacesPlan:
    """Everything stage 2 needs, as data (JSON via to_dict / from_dict). Nothing here moves anything.

    - `surfaces`: what was asked, as given. `taps` / `swipes`: what is planned; `order`: their names in the order
      they run (surfaces in the order given).
    - `skipped`: the faces, or the points of a face, that cannot be probed, each with its reason (unreachable |
      occluded | in_collision | outside_band) and how many points were dropped. Nothing is dropped silently.
    - `unobserved`: per element, the pose DOF (x y z roll pitch yaw) no planned probe constrains.
    - `legs`: one per move between probes (and from "start" when a start position was given). A leg nothing clears
      has `clear=False` and makes the plan not `ok`.
    - `standoff_m`: how far off the nominal face the probe's surface starts (its centre: standoff + radius).
      `travel_m`: the lift back off the start between probes. `max_travel_m`: a tap that travels this far from its
      start met nothing (a miss).
    - `joint_names`: the order of every `ProbeTap.joints`; empty when no robot was given."""

    surfaces: tuple[Surface, ...]
    taps: tuple[ProbeTap, ...]
    swipes: tuple[ProbeSwipe, ...]
    order: tuple[str, ...]
    skipped: tuple[SkippedFace, ...]
    unobserved: Mapping[str, tuple[str, ...]]
    legs: tuple[Leg, ...]
    probe_radius_m: float
    standoff_m: float
    travel_m: float
    max_travel_m: float
    scene_digest: str
    frame_id: str = "world"
    joint_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        put = object.__setattr__
        for label, kind in (("surfaces", Surface), ("taps", ProbeTap), ("swipes", ProbeSwipe),
                            ("skipped", SkippedFace), ("legs", Leg)):
            items = tuple(getattr(self, label))
            if any(not isinstance(item, kind) for item in items):
                raise ValueError(f"ProbeSurfacesPlan.{label} must all be {kind.__name__}")
            put(self, label, items)
        # touch_scene's records carry no checks of their own: store them plain, so the plan equals its JSON round trip
        put(self, "skipped", tuple(SkippedFace(text(s.element, "SkippedFace.element"), text(s.face, "SkippedFace.face"),
                                               str(s.reason), int(s.points)) for s in self.skipped))
        put(self, "legs", tuple(Leg(text(leg.frm, "Leg.frm"), text(leg.to, "Leg.to"), bool(leg.clear),
                                    str(leg.blocked_by), points(leg.via, "Leg.via")) for leg in self.legs))
        put(self, "order", names(self.order, "ProbeSurfacesPlan.order"))
        put(self, "joint_names", names(self.joint_names, "ProbeSurfacesPlan.joint_names"))
        put(self, "unobserved", {text(element, "ProbeSurfacesPlan.unobserved key"):
                                 names(free, f"ProbeSurfacesPlan.unobserved[{element!r}]")
                                 for element, free in dict(self.unobserved).items()})
        for element, free in self.unobserved.items():
            if set(free) - set(DOF):
                raise ValueError(f"ProbeSurfacesPlan.unobserved[{element!r}] holds {free}: pose DOF are {DOF}")
        put(self, "probe_radius_m", number(self.probe_radius_m, "ProbeSurfacesPlan.probe_radius_m", above=0.0))
        put(self, "standoff_m", number(self.standoff_m, "ProbeSurfacesPlan.standoff_m", above=0.0))
        put(self, "travel_m", number(self.travel_m, "ProbeSurfacesPlan.travel_m", at_least=0.0))
        put(self, "max_travel_m", number(self.max_travel_m, "ProbeSurfacesPlan.max_travel_m", above=0.0))
        if not isinstance(self.scene_digest, str):
            raise ValueError(f"ProbeSurfacesPlan.scene_digest must be a string, got {self.scene_digest!r}")
        text(self.frame_id, "ProbeSurfacesPlan.frame_id")

        planned = [tap.name for tap in self.taps] + [swipe.name for swipe in self.swipes]
        twice = sorted({name for name in planned if planned.count(name) > 1})
        if twice:
            raise ValueError(f"ProbeSurfacesPlan: probe names must be unique, repeated: {twice}")
        if START in planned:
            raise ValueError(f"ProbeSurfacesPlan: {START!r} names the arm's start position, not a probe")
        if sorted(self.order) != sorted(planned):
            raise ValueError("ProbeSurfacesPlan.order must name every tap and swipe exactly once: "
                             f"order {list(self.order)} vs planned {planned}")
        for leg in self.legs:
            if leg.to not in planned or (leg.frm not in planned and leg.frm != START):
                raise ValueError(f"ProbeSurfacesPlan: leg {leg.frm!r} -> {leg.to!r} connects a probe the plan does not have")
        for tap in self.taps:
            if tap.joints is not None and len(tap.joints) != len(self.joint_names):
                raise ValueError(f"ProbeSurfacesPlan: tap {tap.name!r} has {len(tap.joints)} joint angles for "
                                 f"joint_names {self.joint_names}")

    # ── reading ───────────────────────────────────────────────────────────────────────────────────────────────────

    @property
    def ok(self) -> bool:
        """Something is planned and every leg is clear. An empty plan is never ok."""
        return bool(self.taps or self.swipes) and all(leg.clear for leg in self.legs)

    def tap(self, name: str) -> ProbeTap:
        for tap in self.taps:
            if tap.name == name:
                return tap
        raise KeyError(name)

    def swipe(self, name: str) -> ProbeSwipe:
        for swipe in self.swipes:
            if swipe.name == name:
                return swipe
        raise KeyError(name)

    def poses(self) -> dict[str, Pose]:
        """Zach's stage 1 question, "what are all the poses you are gonna go to": one robot_msgs Pose per tap and
        swipe, keyed by name, in `order`. Position: the probe's `start_xyz_m` (a tap: the sphere's centre where the
        guarded move begins; a swipe: the first surface point of the slide). Orientation: the tool's +Z along the
        approach (minus the face normal); +X along the travel for a swipe, and for a tap the scene axis least along
        the approach, so the same approach always gives the same frame."""
        taps = {tap.name: tap for tap in self.taps}
        swipes = {swipe.name: swipe for swipe in self.swipes}
        out: dict[str, Pose] = {}
        for name in self.order:
            if name in taps:
                out[name] = _tool_pose(taps[name].start_xyz_m, taps[name].approach, None)
            else:
                out[name] = _tool_pose(swipes[name].start_xyz_m, swipes[name].approach, swipes[name].direction)
        return out

    # ── what stage 2 executes ─────────────────────────────────────────────────────────────────────────────────────

    def tap_spec(self, **guard: Any) -> TouchOffSpec:
        """The TouchOffSpec that runs this plan's taps with run_touch_off, as TouchScenePlan.spec does: one Touch per
        tap in `order` (name, start_xyz_m, approach_dir = approach, via_xyz_m, surface = the tap's element), the
        plan's lift (`travel_z_m` = travel_m) and miss distance (`max_travel_m`) unless the caller's `guard` sets
        them, and the caller's guard (stop_residual_nm, safety, speeds, samples …: the arm's values). Swipes are not
        in it (see `swipe_specs`).

        A tap's vias are those of the move from the probe BEFORE it in `order` (its entry in `legs`). In a plan of
        taps alone, run whole and in order, every move is the one that was routed. Where a swipe comes between two
        taps the move into the second was routed from the swipe's end: run the swipe there (the taps before it, the
        swipe, the taps after it), or the arm is not where that move starts.

        Acceptance: tests/test_probe_surfaces_plan.py::test_tap_spec_runs_the_taps_in_order."""
        from ..touch_off import Touch, TouchOffSpec

        taps = {tap.name: tap for tap in self.taps}
        # WHY surface = the element (as touch_scene): a runner groups its sessions by it, one per scene object
        touches = tuple(Touch(name=name, start_xyz_m=taps[name].start_xyz_m, approach_dir=taps[name].approach,
                              surface=taps[name].element, via_xyz_m=taps[name].via_xyz_m)
                        for name in self.order if name in taps)
        guard.setdefault("travel_z_m", self.travel_m)
        guard.setdefault("max_travel_m", self.max_travel_m)
        guard.setdefault("name", "probe-surfaces")
        return TouchOffSpec(touches=touches, **guard)

    def swipe_specs(self) -> tuple[FollowSurfaceSpec, ...]:
        """One FollowSurfaceSpec per swipe, in `order`: its start and end surface points, the face normal, the set
        force and the speed (skills/contact/follow_surface.py runs each), approaching from where a tap would start.

        Acceptance: tests/test_probe_surfaces_plan.py::test_swipe_specs_describe_each_slide."""
        from ...contact.follow_surface import FollowSurfaceSpec

        swipes = {swipe.name: swipe for swipe in self.swipes}
        # WHY the approach height is the plan's, not FollowSurfaceSpec's 20 mm: the plan starts every probe further
        # off the nominal face than the face may be wrong by (standoff > seed uncertainty). A slide that began
        # nearer than that could begin inside the surface it is looking for.
        return tuple(FollowSurfaceSpec(start_xyz_m=swipes[name].start_xyz_m, end_xyz_m=swipes[name].end_xyz_m,
                                       normal=swipes[name].normal, force_n=swipes[name].force_n,
                                       speed_m_s=swipes[name].speed_m_s,
                                       approach_height_m=self.standoff_m + self.probe_radius_m)
                     for name in self.order if name in swipes)

    # ── data ──────────────────────────────────────────────────────────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """JSON-native (lists, dicts, numbers, strings): `json.loads(json.dumps(d)) == d`."""
        return {"schema": PLAN_SCHEMA, "frame_id": self.frame_id, "scene_digest": self.scene_digest,
                "probe_radius_m": self.probe_radius_m, "standoff_m": self.standoff_m, "travel_m": self.travel_m,
                "max_travel_m": self.max_travel_m, "joint_names": list(self.joint_names),
                "surfaces": [surface.to_dict() for surface in self.surfaces],
                "taps": [tap.to_dict() for tap in self.taps], "swipes": [swipe.to_dict() for swipe in self.swipes],
                "order": list(self.order),
                "skipped": [{"element": s.element, "face": s.face, "reason": s.reason, "points": s.points}
                            for s in self.skipped],
                "unobserved": {element: list(free) for element, free in self.unobserved.items()},
                "legs": [{"frm": leg.frm, "to": leg.to, "clear": leg.clear, "blocked_by": leg.blocked_by,
                          "via": [list(via) for via in leg.via]} for leg in self.legs]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProbeSurfacesPlan:
        if data.get("schema") != PLAN_SCHEMA:
            raise ValueError(f"not a {PLAN_SCHEMA} plan: schema {data.get('schema')!r}")
        return cls(surfaces=tuple(Surface.from_dict(s) for s in data["surfaces"]),
                   taps=tuple(ProbeTap.from_dict(t) for t in data["taps"]),
                   swipes=tuple(ProbeSwipe.from_dict(s) for s in data["swipes"]),
                   order=tuple(data["order"]),
                   skipped=tuple(SkippedFace(s["element"], s["face"], s["reason"], s.get("points", 0))
                                 for s in data["skipped"]),
                   unobserved={element: tuple(free) for element, free in data["unobserved"].items()},
                   legs=tuple(Leg(leg["frm"], leg["to"], leg["clear"], leg.get("blocked_by", ""),
                                  tuple(tuple(via) for via in leg.get("via", ()))) for leg in data["legs"]),
                   probe_radius_m=data["probe_radius_m"], standoff_m=data["standoff_m"], travel_m=data["travel_m"],
                   max_travel_m=data["max_travel_m"], scene_digest=data["scene_digest"],
                   frame_id=data.get("frame_id", "world"), joint_names=tuple(data.get("joint_names", ())))


def _tool_pose(position: Sequence[float], tool_z: Sequence[float], tool_x: Sequence[float] | None) -> Pose:
    from robot_msgs.geometry import Pose

    z = np.asarray(tool_z, float)
    z = z / np.linalg.norm(z)
    hint = np.eye(3)[int(np.argmin(np.abs(z)))] if tool_x is None else np.asarray(tool_x, float)
    x = hint - z * float(hint @ z)
    x = x / np.linalg.norm(x)
    frame = np.eye(4)
    frame[:3, 0], frame[:3, 1], frame[:3, 2], frame[:3, 3] = x, np.cross(z, x), z, np.asarray(position, float)
    return Pose.from_matrix(frame)


def plan_probe_surfaces(scene: CollisionScene, surfaces: Sequence[Surface], *, probe_radius_m: float,
                        robot=None, base_xyz_m: Sequence[float] = (0.0, 0.0, 0.0),
                        start_xyz_m: Sequence[float] | None = None, seed_uncertainty_m: float = 0.020,
                        standoff_m: float | None = None, travel_m: float = 0.030, inset_m: float | None = None,
                        side_faces: int = 8, cylinder_arc_deg: float = 100.0) -> ProbeSurfacesPlan:
    """Plan the probes of `surfaces` on `scene`. Pure and deterministic: the same inputs give an equal `to_dict()`,
    no input is mutated, no backend is imported.

    - `Surface.face` picks faces by name ("+z" = primitive 0, "p1:+x", "side@90"); "*" picks every face of the
      element, each probed with `probe`. A face name the element does not have raises KeyError naming the element's
      faces; an unknown element raises KeyError.
    - Taps: `tap_layout` over the face after its inset (`Surface.inset_m`, else `inset_m`, else probe radius + half
      the seed uncertainty, as touch_scene). Start = seed point + normal x (standoff + radius); approach = -normal.
      `standoff_m` defaults to the seed uncertainty + 5 mm and must exceed the seed uncertainty (touch_scene's rule:
      a start closer than the face may be would begin inside the object).
    - Dropped points say why, per face, in `skipped` (touch_scene's reasons: unreachable, occluded, in_collision,
      outside_band) with how many points were dropped. Nothing is silently dropped.
    - Follow: `lines` slides along the face's long (or short) axis, inset as taps; a face too narrow for `lines`
      gets one.
    - `robot` (optional, duck-typed, the caller's copy of the arm):
      `robot.inverse_kinematics(xyz, seed=None) -> Mapping[str, float]`, raising when out of reach (touch_scene's
      protocol: every existing copy works). When the copy ALSO has
      `robot.probe_joints(xyz, approach, seed=None) -> Mapping[str, float]` the planner asks that instead, so a
      6-DOF copy can hold its probe along the approach and refuse configurations whose links meet the scene.
      With a robot `ProbeTap.joints` and `plan.joint_names` are filled; without, `joints is None`.
    - Order: surfaces in the order given; within a face a serpentine walk. Legs between lifted tops are routed:
      straight when clear, else up and over at the lowest height that clears what blocks the straight leg, else
      touch_scene's sideways detour; a leg nothing clears has `clear=False` and makes `plan.ok` False. Every leg
      polyline stays at least probe radius + seed uncertainty from every element.
    - `unobserved` per element from `touch_scene.observability` over the planned taps and swipe lines.

    Where the bullets above leave room, the acceptance tests hold the planner to this (said again in the tests):
    - A face narrower than twice its inset is probed on its centreline (its inset rectangle has no width: taps in
      one line, one swipe), not skipped.
    - A swipe's legs arrive above its start and leave above its end, each normal x (standoff + radius + travel) off
      the nominal face: the tap's lift, applied to the swipe's two ends.
    - No element is exempt from a leg's clearance, not even the two the leg connects (a lifted top is already more
      than radius + uncertainty off its own face, and the element being probed may be off by the uncertainty too).
    - Occluded means what it means in touch_scene: the line from `base_xyz_m` to the start passes through the
      element being probed itself. Other elements in the way are the approach's and the legs' business.

    What the planner decides beyond the bullets (each has its WHY where it is done):
    - Occluded is the planner's stand-in for the arm's body, so it is judged only when nobody better can: without
      a robot, or with one that has `inverse_kinematics` alone. A copy with `probe_joints` checks its own links
      and decides for itself (it reaches over a low rail to the face that looks away from it; the line cannot).
      A cylinder's side stations outside `cylinder_arc_deg` are skipped either way (360 probes them all).
    - A point is judged on the scene first (occluded, then in_collision) and the robot is asked last, so a point
      has the same reason with or without a robot, and the robot is not asked about points already refused.
    - The robot is asked for the lifted top and the start with `probe_joints` (when it has it), and for the far end
      of the travel with `inverse_kinematics`: the far end lies inside the nominal solid, where a link check
      against the nominal scene would refuse every touch. A refusal's own words become the reason
      ("unreachable: <what the copy said>").
    - `skipped` has one entry per face and reason, with the number of points it cost.
    - A tap is named for its place in the face's layout ("<element>/<p<i>:face>/<index>"), not its turn in the
      walk; each face is walked from the end of its layout nearer to where the probe already is, and the faces of
      one "*" are taken nearest first (from the arm's base while the probe is nowhere yet).
    - A probe coming down beside another shape of its OWN element (an L's other leg) is in_collision when that
      shape is within the probe's radius of the probe's path.
    - Follow on a face with no length left after its inset plans nothing and says so (outside_band).

    Acceptance: tests/test_probe_surfaces_plan.py (one test per bullet; the implementer never edits it)."""
    surfaces = tuple(surfaces)
    if any(not isinstance(surface, Surface) for surface in surfaces):
        raise ValueError("plan_probe_surfaces: surfaces must all be Surface")
    radius = number(probe_radius_m, "probe_radius_m", above=0.0)
    uncertainty = number(seed_uncertainty_m, "seed_uncertainty_m", at_least=0.0)
    standoff = uncertainty + STANDOFF_MARGIN_M if standoff_m is None else number(standoff_m, "standoff_m")
    if standoff <= uncertainty:
        # WHY refuse (touch_scene's rule): a start closer than the face may be would begin inside the object
        raise ValueError(f"standoff_m {standoff} m must exceed the seed uncertainty {uncertainty} m")
    plan_inset = radius + uncertainty / 2 if inset_m is None else number(inset_m, "inset_m", at_least=0.0)
    arc_deg = number(cylinder_arc_deg, "cylinder_arc_deg", above=0.0)
    if robot is not None and not hasattr(robot, "inverse_kinematics"):
        raise ValueError("plan_probe_surfaces: robot must have inverse_kinematics(xyz, seed=None) "
                         "(touch_scene's protocol)")
    setup = Setup(scene=scene, robot=robot, base_m=np.array(xyz(base_xyz_m, "base_xyz_m")), probe_radius_m=radius,
                  standoff_m=standoff, travel_m=number(travel_m, "travel_m", at_least=0.0),
                  max_travel_m=standoff + uncertainty + MISS_MARGIN_M, clearance_m=radius + uncertainty)
    start = None if start_xyz_m is None else np.array(xyz(start_xyz_m, "start_xyz_m"))

    planned: list[Planned] = []
    skipped: list[SkippedFace] = []
    asked_before: Counter[tuple[str, str]] = Counter()     # per face: the taps (or slides) earlier surfaces asked of it
    for surface, faces in faces_asked(scene, surfaces, whole(side_faces, "side_faces")):
        waiting = list(faces)
        while waiting:
            here = tops(setup, planned[-1].probe)[1] if planned else start
            # the faces of one "*" in the order that keeps the walk short: always the nearest one next (to the
            # arm's base while the probe is nowhere yet)
            face = waiting.pop(nearest_face(waiting, setup.base_m if here is None else here, setup.top_m))
            key = (face.element, face.face)
            kept, refusals = plan_face(
                setup, surface, face, plan_inset if surface.inset_m is None else surface.inset_m, arc_deg,
                first_index=asked_before[key], here_m=here, seed=planned[-1].joints if planned else None)
            asked_before[key] += points_asked(surface.probe)
            planned.extend(kept)
            skipped.extend(SkippedFace(face.element, face.face, reason, count)
                           for reason, count in sorted(Counter(refusals).items()))

    legs, vias_into = _routed_legs(setup, planned, start)
    joint_names: tuple[str, ...] = ()
    if robot is not None:
        joint_names = joint_order(robot, next((one.joints for one in planned if one.joints is not None), {}))
    probes = [dataclasses.replace(one.probe, via_xyz_m=vias_into.get(one.probe.name, ())) for one in planned]
    taps = tuple(dataclasses.replace(probe, joints=None if one.joints is None else in_order(one.joints, joint_names))
                 for one, probe in zip(planned, probes, strict=True) if isinstance(probe, ProbeTap))
    return ProbeSurfacesPlan(
        surfaces=surfaces, taps=taps, swipes=tuple(probe for probe in probes if isinstance(probe, ProbeSwipe)),
        order=tuple(probe.name for probe in probes), skipped=tuple(skipped),
        unobserved=_unobserved(scene, surfaces, probes), legs=legs, probe_radius_m=radius, standoff_m=standoff,
        travel_m=setup.travel_m, max_travel_m=setup.max_travel_m, scene_digest=scene.digest(),
        frame_id=scene.header.frame_id, joint_names=joint_names)


def _routed_legs(setup: Setup, planned: Sequence[Planned], start: Any,
                 ) -> tuple[tuple[Leg, ...], dict[str, tuple[tuple[float, float, float], ...]]]:
    """One Leg per move, in the order the probes run (from "start" when the arm's start position was given), and
    per probe the waypoints of the move that brings the probe to it."""
    legs: list[Leg] = []
    vias_into: dict[str, tuple[tuple[float, float, float], ...]] = {}
    here_name, here = (START, start) if start is not None else ("", None)
    for one in planned:
        arrive, leave = tops(setup, one.probe)
        if here is not None:
            vias, in_the_way = route_leg(setup.scene, here, arrive, setup.clearance_m, setup.robot)
            vias_into[one.probe.name] = tuple(xyz(via, "via") for via in vias)
            legs.append(Leg(here_name, one.probe.name, not in_the_way, in_the_way, vias_into[one.probe.name]))
        here_name, here = one.probe.name, leave
    return tuple(legs), vias_into


def _unobserved(scene: CollisionScene, surfaces: Sequence[Surface],
                probes: Sequence[ProbeTap | ProbeSwipe]) -> dict[str, tuple[str, ...]]:
    """Per element asked for, the pose DOF its planned probes leave free (touch_scene.observability): every tap is
    a point on its face, and a slide is seen as its two ends (a line in a plane constrains what its ends do)."""
    unobserved: dict[str, tuple[str, ...]] = {}
    for element_id in dict.fromkeys(surface.element for surface in surfaces):
        normals: list[tuple[float, float, float]] = []
        touched: list[tuple[float, float, float]] = []
        for probe in probes:
            if probe.element != element_id:
                continue
            ends = (probe.seed_point_xyz_m,) if isinstance(probe, ProbeTap) else (probe.start_xyz_m, probe.end_xyz_m)
            normals.extend(probe.normal for _ in ends)
            touched.extend(ends)
        element = scene.element(element_id)
        unobserved[element_id] = observability(normals, touched, element.pose.to_matrix()[:3, 3],
                                               _rotation_scale_m(element))
    return unobserved


def _rotation_scale_m(element: CollisionElement) -> float:
    """The length that makes a rotation comparable with a translation in observability's rank test: half the
    element's largest solid dimension, at least 5 cm (touch_scene's scale, so both planners call the same DOF
    unobserved)."""
    from robot_msgs.shape import SolidPrimitive

    largest = max((float(np.max(np.asarray(shape.dimensions, float))) for shape, _ in element.shapes()
                   if isinstance(shape, SolidPrimitive)), default=0.1)
    return max(largest / 2, 0.05)


__all__ = ["PLAN_SCHEMA", "START", "ProbeSurfacesPlan", "plan_probe_surfaces"]
