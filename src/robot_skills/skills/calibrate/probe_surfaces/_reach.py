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

UNREACHABLE = "unreachable"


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
                   ) -> tuple[Mapping[str, float] | None, str]:
    """Can the copy make one guarded touch: (its joints at the start, "") or (None, "unreachable: <why>").

    It is asked for the lifted top, the start and the far end of the travel (touch_scene's three points), each
    seeded from the one before. At the top and the start the probe is in free air and is held along the approach
    (`probe_joints` when the copy has it).

    WHY the far end is asked for reach only (`inverse_kinematics`): it lies beyond the nominal face, inside the
    nominal solid. The probe only gets there when the face is NOT where the scene says, so a link check against
    that same scene would refuse every touch for a collision that cannot happen."""
    try:
        at_top = ask_joints(robot, top_m, approach, seed)
        at_start = ask_joints(robot, start_m, approach, at_top)
        ask_joints(robot, far_m, None, at_start)
    except Exception as error:  # noqa: BLE001  (a copy's IK raises its own type)
        return None, unreachable(error)
    return at_start, ""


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
