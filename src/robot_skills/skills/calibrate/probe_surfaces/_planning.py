"""Planning the probes of ONE face: which of its taps and slides can be made, and why the others cannot.

Every point the layout puts on a face is either planned or refused with one of touch_scene's reasons (occluded,
in_collision, unreachable, outside_band): nothing is dropped silently. Two working records live here (Setup,
Planned); neither is saved or leaves the package.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from robot_msgs.manipulation.collision_scene import CollisionScene

from ..touch_scene import _Face, _segment_hits
from ._faces import faces_away, is_side_station, other_shapes, swipe_lines, tap_points
from ._legs import SKIM_M
from ._reach import holds_approach, reach_along, reach_of_touch
from .follow import Follow
from .probe_swipe import ProbeSwipe
from .probe_tap import ProbeTap
from .surface import Surface
from .taps import Taps

# touch_scene's words for its reasons, so a plan made here reads like one made there
OCCLUDED = "occluded: the line from the arm's base passes through the object"
FACES_AWAY = "occluded: faces away from the arm's base"
IN_COLLISION = "in_collision"
# the one use of outside_band without a height band: the band the inset leaves holds no slide
NO_LENGTH = "outside_band: no length of the face is left to slide along after its inset"


@dataclass(frozen=True, eq=False)
class Setup:
    """What one call of plan_probe_surfaces holds fixed: the scene, the caller's copy of the arm, where the arm
    reaches from, and the probe's distances. The distances are along a face's outward normal, from the NOMINAL
    face, except `clearance_m`."""

    scene: CollisionScene
    robot: Any                    # the caller's copy of the arm, or None
    base_m: np.ndarray            # where the arm reaches from (the line of sight's origin)
    probe_radius_m: float
    standoff_m: float             # the probe's SURFACE where a guarded move begins
    travel_m: float               # the lift from that start to the top, where moves between probes arrive and leave
    max_travel_m: float           # from the start: a tap that travels this far met nothing
    clearance_m: float            # probe radius + seed uncertainty: what a move keeps from every other element

    @property
    def start_m(self) -> float:
        """The probe's CENTRE where a guarded move begins."""
        return self.standoff_m + self.probe_radius_m

    @property
    def top_m(self) -> float:
        """The probe's centre at the lifted top."""
        return self.start_m + self.travel_m

    @property
    def judges_by_line_of_sight(self) -> bool:
        """Is "occluded" the planner's to say? Only when nobody better can: no copy of the arm, or one that knows
        positions alone.

        WHY: the line from the arm's base to the start is a stand-in for the arm's own body (the back of a post
        is reached through the post). A copy with `probe_joints` checks its real links, and it reaches places the
        line cannot see: over a low rail to the face that looks away from it, which is the inside face of a
        conveyor's near rail. With such a copy the stand-in would skip faces the arm can touch, so the copy decides."""
        return self.robot is None or not holds_approach(self.robot)


@dataclass(frozen=True, eq=False)
class Planned:
    """One probe as planned, before the move that brings the probe to it is routed, with the copy's joints there
    (at a tap's start; for a slide, at the start above its END, where the arm is when the slide is over). The
    copy's next answer is asked from them. None without a copy."""

    probe: ProbeTap | ProbeSwipe
    joints: Mapping[str, float] | None


def points_asked(probe: Taps | Follow) -> int:
    """How many taps, or slides, a probe type asks of one face."""
    return probe.points if isinstance(probe, Taps) else probe.lines


def tops(setup: Setup, probe: ProbeTap | ProbeSwipe) -> tuple[np.ndarray, np.ndarray]:
    """Where a move arrives at a probe and where the next one leaves from: a tap's lifted top (both), or the same
    lift above a slide's start and above its end."""
    if isinstance(probe, ProbeTap):
        top = np.asarray(probe.start_xyz_m) - np.asarray(probe.approach) * setup.travel_m
        return top, top
    lift = np.asarray(probe.normal) * setup.top_m
    return np.asarray(probe.start_xyz_m) + lift, np.asarray(probe.end_xyz_m) + lift


def plan_face(setup: Setup, surface: Surface, face: _Face, inset_m: float, cylinder_arc_deg: float, first_index: int,
              here_m: np.ndarray | None, seed: Mapping[str, float] | None) -> tuple[list[Planned], list[str]]:
    """The probes of one face in the order they run, and one reason per tap or slide that cannot be made.

    - `first_index`: the index the face's first tap (or slide) is named with. A tap is named for its place in the
      layout, not its turn in the walk, so "belt/p0:+z/4" is the same spot whichever way the face is walked and
      whichever points are refused.
    - `here_m`: where the probe is before this face (None: nowhere yet). The face is walked from the end of its
      layout nearer to it, so the move onto the face is the short one.
    - `seed`: the copy's joints at the last probe planned, where its next answer is asked from."""
    probe = surface.probe
    if is_side_station(face) and faces_away(face, setup.base_m, cylinder_arc_deg):
        lines = len(swipe_lines(face, probe, inset_m)) if isinstance(probe, Follow) else probe.points
        return [], [FACES_AWAY] * max(lines, 1)
    rest = other_shapes(setup.scene, face)
    if isinstance(probe, Taps):
        return _plan_taps(setup, face, rest, tap_points(face, probe, inset_m), first_index, here_m, seed)
    return _plan_swipes(setup, face, rest, probe, swipe_lines(face, probe, inset_m), first_index, here_m, seed)


def _plan_taps(setup: Setup, face: _Face, rest: CollisionScene | None, points: Sequence[np.ndarray], first_index: int,
               here_m: np.ndarray | None, seed: Mapping[str, float] | None) -> tuple[list[Planned], list[str]]:
    walk = list(enumerate(points, start=first_index))
    lift = face.normal * setup.top_m
    if _nearer(here_m, points[-1] + lift, points[0] + lift):
        walk.reverse()
    planned: list[Planned] = []
    refusals: list[str] = []
    for index, point in walk:
        refusal = _approach_refusal(setup, face, rest, point)
        joints = None
        if not refusal and setup.robot is not None:
            joints, refusal = _reach(setup, face, point, seed)
        if refusal:
            refusals.append(refusal)
            continue
        tap = ProbeTap(name=f"{face.element}/{face.face}/{index}", surface=f"{face.element}:{face.face}",
                       element=face.element, face=face.face, start_xyz_m=_record(point + face.normal * setup.start_m),
                       approach=_record(-face.normal), seed_point_xyz_m=_record(point), normal=_record(face.normal))
        planned.append(Planned(tap, joints))
        seed = joints if joints is not None else seed
    return planned, refusals


def _plan_swipes(setup: Setup, face: _Face, rest: CollisionScene | None, follow: Follow,
                 lines: Sequence[tuple[np.ndarray, np.ndarray]], first_index: int, here_m: np.ndarray | None,
                 seed: Mapping[str, float] | None) -> tuple[list[Planned], list[str]]:
    if not lines:
        return [], [NO_LENGTH]
    walk = list(enumerate(lines, start=first_index))
    lift = face.normal * setup.top_m
    if _nearer(here_m, lines[-1][1] + lift, lines[0][0] + lift):
        # the same slides the other way round: last one first, each from its far end
        walk = [(index, (end, start)) for index, (start, end) in reversed(walk)]
    planned: list[Planned] = []
    refusals: list[str] = []
    for index, (start, end) in walk:
        # a slide comes down on its start like a tap and lifts off its end like one: both are judged as taps
        refusal = (_approach_refusal(setup, face, rest, start) or _approach_refusal(setup, face, rest, end)
                   or _met(_in_the_way(setup, face, rest, start, end), "slide"))
        joints = None
        if not refusal and setup.robot is not None:
            joints, refusal = _reach_slide(setup, face, start, end, follow.spacing_m, seed)
        if refusal:
            refusals.append(refusal)
            continue
        swipe = ProbeSwipe(name=f"{face.element}/{face.face}/s{index}", surface=f"{face.element}:{face.face}",
                           element=face.element, face=face.face, start_xyz_m=_record(start), end_xyz_m=_record(end),
                           normal=_record(face.normal), spacing_m=follow.spacing_m, force_n=follow.force_n,
                           speed_m_s=follow.speed_m_s)
        planned.append(Planned(swipe, joints))
        seed = joints if joints is not None else seed
    return planned, refusals


def _nearer(here_m: np.ndarray | None, one_m: np.ndarray, other_m: np.ndarray) -> bool:
    """Is `one_m` strictly nearer to where the probe is than `other_m`? False when the probe is nowhere yet."""
    return here_m is not None and float(np.linalg.norm(one_m - here_m)) < float(np.linalg.norm(other_m - here_m))


def _approach_refusal(setup: Setup, face: _Face, rest: CollisionScene | None, point: np.ndarray) -> str:
    """Why the probe cannot come down on `point` of the face, from the scene alone: occluded (the line from the
    arm's base to the start passes through the element itself, when that is the planner's to judge) or in_collision
    (the approach from the lifted top meets something else). "" when nothing is in the way."""
    start = point + face.normal * setup.start_m
    if setup.judges_by_line_of_sight and _segment_hits(setup.scene, face.element, setup.base_m, start, 0.0):
        return OCCLUDED
    return _met(_in_the_way(setup, face, rest, point + face.normal * setup.top_m, point), "approach")


def _in_the_way(setup: Setup, face: _Face, rest: CollisionScene | None, from_m: np.ndarray, to_m: np.ndarray) -> str:
    """What the probe would meet on the way from `from_m` to `to_m` (points on the face or off it along its
    normal), or "" when nothing is in the way.

    - Another element: anything within `clearance_m` (probe radius + seed uncertainty) of that line.
    - Another shape of the face's own element: anything within the probe's radius of where the probe's centre
      really runs (never nearer the face than its radius). WHY the radius alone: the shapes of one element move
      together, so the seed uncertainty does not come between them; and a shape that only meets the probe where the
      face itself does (a neighbour flush with the face, the frame under a plate) is not in the way."""
    for other in setup.scene.ids:
        if other != face.element and _segment_hits(setup.scene, other, from_m, to_m, setup.clearance_m):
            return other
    if rest is not None:
        # WHY the two hairs: a probe resting on the face is exactly one radius from a flush neighbour, and one
        # touching a wall beside the face is exactly one radius from the wall. The centre is run a hair higher than
        # it rests and the shape is reached for a hair further than the radius, so flush is always clear, touching
        # sideways always is not, and rounding decides neither.
        resting = setup.probe_radius_m + 2 * SKIM_M
        run = [point + face.normal * max(resting - float((point - face.center) @ face.normal), 0.0)
               for point in (from_m, to_m)]
        if _segment_hits(rest, face.element, run[0], run[1], setup.probe_radius_m + SKIM_M):
            return f"another shape of {face.element}"
    return ""


def _met(in_the_way: str, move: str) -> str:
    return f"{IN_COLLISION}: the {move} meets {in_the_way}" if in_the_way else ""


def _reach(setup: Setup, face: _Face, point: np.ndarray, seed: Mapping[str, float] | None,
           ) -> tuple[Mapping[str, float] | None, str]:
    """Ask the copy for a touch on `point`: (its joints at the start, "") or (None, "unreachable: <why>")."""
    start = point + face.normal * setup.start_m
    return reach_of_touch(setup.robot, point + face.normal * setup.top_m, start,
                          start - face.normal * setup.max_travel_m, _record(-face.normal), seed,
                          touch_m=point + face.normal * setup.probe_radius_m, tolerance_m=setup.probe_radius_m)


def _reach_slide(setup: Setup, face: _Face, start: np.ndarray, end: np.ndarray, spacing_m: float,
                 seed: Mapping[str, float] | None) -> tuple[Mapping[str, float] | None, str]:
    """Can the copy make one slide: come down on `start` like a tap, slide to `end` in contact, lift off `end` like
    a tap, all on ONE posture: (its joints at the start, "") or (None, "unreachable: <why>").

    WHY the whole line, not its two ends: the slide is one move in contact, so one posture must carry it from end to
    end; two ends each reachable on a different IK branch are not a slide. It is asked first from `seed` (the
    posture the arm arrives in), then from the copy's own default: the branch nearest the last probe is not always
    one that carries the whole line, and the arm may change branch in free air before it comes down. The first
    refusal is the one reported."""
    first_refusal = ""
    for arrival in (seed, None):
        at_start, refusal = _reach(setup, face, start, arrival)
        if not refusal:
            along, refusal = reach_along(setup.robot, _slide_points(setup, face, start, end, spacing_m),
                                         _record(-face.normal), at_start, setup.probe_radius_m)
            if not refusal:
                _, refusal = _reach(setup, face, end, along)
        if not refusal:
            return at_start, ""
        first_refusal = first_refusal or refusal
    return None, first_refusal


def _slide_points(setup: Setup, face: _Face, start: np.ndarray, end: np.ndarray, spacing_m: float,
                  ) -> list[np.ndarray]:
    """The probe's centre resting on the nominal face every `spacing_m` from a slide's start to its end (both ends
    included): where the executor will ask the arm, one station after the other."""
    length = float(np.linalg.norm(end - start))
    count = max(int(np.ceil(length / spacing_m)), 1) + 1
    return [start + (end - start) * fraction + face.normal * setup.probe_radius_m
            for fraction in np.linspace(0.0, 1.0, count)]


def _record(vector: np.ndarray) -> tuple[float, float, float]:
    """A point or direction as the three plain floats a record stores (+ 0.0: a zero is 0.0, never -0.0)."""
    return tuple(float(value) + 0.0 for value in vector)  # type: ignore[return-value]
