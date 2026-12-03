"""Asking the caller's copy of the arm: can it make this touch, and with which joints. No type lives here.

The copy is duck-typed (touch_scene's protocol, so every existing copy works):

    robot.inverse_kinematics(xyz, seed=None) -> Mapping[str, float]      # raises when out of reach
    robot.probe_joints(xyz, approach, seed=None) -> Mapping[str, float]   # optional: holds the probe along `approach`
                                                                          # and refuses joints whose links meet the
                                                                          # scene
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

UNREACHABLE = "unreachable"
# one line of every refusal for a posture that cannot be reached by a continuous move from the one before
BRANCH_CHANGE = "the arm would have to change IK branch mid-move"
# how many postures between two answers are looked at to see that the probe goes straight between them: a branch
# change swings the probe decimetres away from the straight move, so a coarse look is enough to see it
_CONTINUITY_SAMPLES = 16


def holds_approach(robot: Any) -> bool:
    """Does the copy answer `probe_joints` (the probe held along the approach, its own links kept off the scene)?"""
    return hasattr(robot, "probe_joints")


def ask_joints(robot: Any, xyz_m: Sequence[float], approach: Sequence[float] | None = None,
               seed: Mapping[str, float] | None = None) -> Mapping[str, float]:
    """The copy's joints with the probe's centre at `xyz_m`: `probe_joints` when an `approach` is given and the copy
    has it, else `inverse_kinematics`. Asked from `seed` (the last pose reached) and, when that fails, from the
    copy's own default (touch_scene's order). Raises whatever the copy raises when both fail."""
    point = tuple(float(value) for value in xyz_m)

    def solve(from_seed: Mapping[str, float] | None) -> Mapping[str, float]:
        if approach is not None and holds_approach(robot):
            return robot.probe_joints(point, tuple(float(value) for value in approach), seed=from_seed)
        return robot.inverse_kinematics(point, seed=from_seed)

    if seed is not None:
        try:
            return solve(seed)
        except Exception:  # noqa: BLE001, S110  (a copy's IK raises its own type): ask again from its default
            pass
    return solve(None)


def reach_of_touch(robot: Any, top_m: Sequence[float], start_m: Sequence[float], far_m: Sequence[float],
                   approach: Sequence[float], seed: Mapping[str, float] | None,
                   touch_m: Sequence[float] | None = None, tolerance_m: float = 0.0,
                   ) -> tuple[Mapping[str, float] | None, str]:
    """Can the copy make one guarded touch: (its joints at the start, "") or (None, "unreachable: <why>").

    It is asked for the lifted top, the start and the far end of the travel (touch_scene's three points) and, when
    `touch_m` is given, for the nominal touch: the probe's centre resting on the nominal face. At the top, the start
    and the touch the probe is in free air (or just resting) and is held along the approach (`probe_joints` when the
    copy has it).

    Without `touch_m`: top, start, far end, each seeded from the one before (touch_scene's order). With it: the
    touch first (seeded from `seed`), then the start from the touch, the top from the start, the far end from the
    touch; when that does not give one continuous move, top, start and touch the other way round (the posture the
    arm comes down in, carried to the face). The first refusal is the one reported.

    WHY the touch is asked, and asked first: the move from the start to the face lowers the whole arm by the
    standoff. A posture whose wrist is just clear of a neighbour at the start can come inside the copy's link margin
    on the way down; asked at the contact, a copy that returns the valid IK branch nearest its seed then answers with
    another branch (a wrist flipped half a turn mid-move), which no guarded move can do. Asking the lowest pose
    first and seeding the higher ones from it carries the branch that is valid where the arm is nearest the scene
    up to the start, so the joints the plan stores are on the branch the touch is made with. When the copy also
    has `tool_position`, the move between the two must keep the probe within `tolerance_m` of the straight line
    (moves_straight); a refusal says so.

    WHY the far end is asked for reach only (`inverse_kinematics`): it lies beyond the nominal face, inside the
    nominal solid. The probe only gets there when the face is NOT where the scene says, so a link check against
    that same scene would refuse every touch for a collision that cannot happen."""
    if touch_m is None:
        try:
            at_top = ask_joints(robot, top_m, approach, seed)
            at_start = ask_joints(robot, start_m, approach, at_top)
            ask_joints(robot, far_m, None, at_start)
        except Exception as error:  # noqa: BLE001  (a copy's IK raises its own type)
            return None, unreachable(error)
        return at_start, ""
    refusal = ""
    for lowest_first in (True, False):
        try:
            if lowest_first:
                at_touch = ask_joints(robot, touch_m, approach, seed)
                at_start = ask_joints(robot, start_m, approach, at_touch)
                ask_joints(robot, top_m, approach, at_start)
            else:
                at_start = ask_joints(robot, start_m, approach, ask_joints(robot, top_m, approach, seed))
                at_touch = ask_joints(robot, touch_m, approach, at_start)
            ask_joints(robot, far_m, None, at_touch)
        except Exception as error:  # noqa: BLE001  (a copy's IK raises its own type)
            refusal = refusal or unreachable(error)
            continue
        if moves_straight(robot, at_start, at_touch, tolerance_m):
            return at_start, ""
        refusal = refusal or f"{UNREACHABLE}: {BRANCH_CHANGE}"
    return None, refusal


def reach_along(robot: Any, points_m: Sequence[Sequence[float]], approach: Sequence[float],
                seed: Mapping[str, float] | None, tolerance_m: float) -> tuple[Mapping[str, float] | None, str]:
    """Can the copy slide the probe through `points_m` in order, held along `approach`, as ONE continuous move:
    (its joints at the LAST point, where the slide lifts off, "") or (None, "unreachable: <why>"). Each point is
    asked seeded from the one before (`probe_joints` when the copy has it), and each step must be a straight move of
    the probe (moves_straight), so a slide whose posture is refused partway (a link meeting a neighbour) and that
    the copy would finish on another IK branch is refused here, not discovered in contact."""
    previous = seed
    try:
        for index, point in enumerate(points_m):
            answer = ask_joints(robot, point, approach, previous)
            if index > 0 and not moves_straight(robot, previous, answer, tolerance_m):
                return None, f"{UNREACHABLE}: {BRANCH_CHANGE}"
            previous = answer
    except Exception as error:  # noqa: BLE001  (a copy's IK raises its own type)
        return None, unreachable(error)
    return previous, ""


def moves_straight(robot: Any, from_joints: Mapping[str, float] | None, to_joints: Mapping[str, float] | None,
                   tolerance_m: float) -> bool:
    """Does moving every joint linearly from `from_joints` to `to_joints` keep the probe's centre within
    `tolerance_m` of the straight line between the two ends? True when it cannot be told: no `tool_position` or no
    `joint_names` on the copy, or a missing end.

    WHY: a copy that answers the valid IK branch nearest its seed answers ANOTHER branch when the seed's branch is
    refused at the next point; joint angles alone do not say so (any threshold on them is arbitrary), but the probe
    does: between two branches it swings far off the move it was asked to make."""
    names = tuple(getattr(robot, "joint_names", ()) or ())
    if from_joints is None or to_joints is None or not names or not hasattr(robot, "tool_position"):
        return True
    begin = np.array([float(from_joints[name]) for name in names])
    end = np.array([float(to_joints[name]) for name in names])
    first = np.asarray(robot.tool_position(begin), float)
    last = np.asarray(robot.tool_position(end), float)
    chord = last - first
    length_sq = float(chord @ chord)
    for fraction in np.linspace(0.0, 1.0, _CONTINUITY_SAMPLES + 1)[1:-1]:
        here = np.asarray(robot.tool_position(begin + (end - begin) * fraction), float)
        along = 0.0 if length_sq == 0.0 else float(np.clip((here - first) @ chord / length_sq, 0.0, 1.0))
        if float(np.linalg.norm(here - (first + along * chord))) > tolerance_m:
            return False
    return True


def unreachable(error: Exception) -> str:
    """The skip reason for a pose the copy refused: its own words (the first line), so "the links meet rail_near"
    reaches the plan. A copy that words a cause the same way every time gets one line per cause, with a count."""
    said = str(error).strip()
    if not said:
        return f"{UNREACHABLE}: no joint solution ({type(error).__name__})"
    return f"{UNREACHABLE}: {said.splitlines()[0]}"


def can_reach(robot: Any, points_m: Sequence[Sequence[float]]) -> bool:
    """Does the copy reach every one of these points (the waypoints of a move: no approach to hold)? True without
    a copy: there is nobody to ask."""
    if robot is None:
        return True
    try:
        for point in points_m:
            ask_joints(robot, point)
    except Exception:  # noqa: BLE001  (a copy's IK raises its own type)
        return False
    return True


def joint_order(robot: Any, answer: Mapping[str, float]) -> tuple[str, ...]:
    """The order joint angles are stored in: the copy's own `joint_names` when it declares them, else the order of
    its first answer."""
    return tuple(getattr(robot, "joint_names", ()) or answer)


def in_order(answer: Mapping[str, float], joint_names: Sequence[str]) -> tuple[float, ...]:
    """A copy's answer as angles in `joint_names` order. A joint the answer does not have is the copy's mistake."""
    missing = [name for name in joint_names if name not in answer]
    if missing:
        raise ValueError(f"the robot copy's answer has no angle for {missing}; it has {list(answer)}")
    return tuple(float(answer[name]) for name in joint_names)
