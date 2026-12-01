"""Moving-goal intercept: the END side of the two-way sync (pick_loop_agent docs/DESIGN.md sharpening #2).

For a target that moves (a belt), where the arm must go depends on when it gets there, and when it gets there
depends on the plan to where it must go. Fixed-point iteration on the arrival time:

    T0     = plan(start, goal(t_s))
    goal_k = goal(t_s + T_{k-1})
    T_k    = plan(start, goal_k)          until |T_k - T_{k-1}| < tol, at most `max_iterations` plans

WHY a fixed point and not a closed form (Zach, Dec 1 2026: "the end point is moving and so is the start point"):
the planner is a black box (Ruckig segments, straight Cartesian lines, dwells), so the only thing we can ask it is
"how long to here?". For a constant-velocity target and an arm whose time-to-reach grows at most 1 s per metre of
goal shift faster than the target moves (target speed < the arm's marginal speed), the map is a contraction and the
iteration converges geometrically, with ratio about target speed / arm speed. The unit tests check it against the
analytic intercept of a constant-speed arm.

Pure: no robot_msgs, no numpy; the loop wires it in (loop.PickLoop._choose) when a candidate carries a velocity.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

Vector = tuple[float, float, float]
Plan = TypeVar("Plan")

MAX_ITERATIONS = 5
TOLERANCE_S = 1e-3


@dataclass(frozen=True)
class Intercept(Generic[Plan]):
    goal: Vector  # where the target is at the arrival time
    arrival_s: float  # start_s + the last plan's time-to-goal
    plan: Plan  # the last plan (to `goal`)
    durations_s: tuple[float, ...]  # T_0, T_1, ... (one per plan)
    converged: bool  # |T_k - T_{k-1}| < tol before the cap
    first_goal: Vector  # the target where it was at start_s (what a static plan would aim at)

    @property
    def iterations(self) -> int:
        return len(self.durations_s)

    @property
    def goal_shift_m(self) -> float:
        """How far the end point moved over the iteration (from where the target was at start_s)."""
        return _distance(self.goal, self.first_goal)


def constant_velocity(xyz: Sequence[float], velocity: Sequence[float], seen_s: float) -> Callable[[float], Vector]:
    """goal(t) for a target seen at `xyz` at `seen_s` moving at `velocity` (m/s)."""
    x, y, z = (float(v) for v in xyz)
    vx, vy, vz = (float(v) for v in velocity)
    return lambda t_s: (x + vx * (t_s - seen_s), y + vy * (t_s - seen_s), z + vz * (t_s - seen_s))


def solve_intercept(
    plan_to: Callable[[Vector], tuple[Plan, float] | None],
    goal_at: Callable[[float], Vector],
    start_s: float,
    *,
    tolerance_s: float = TOLERANCE_S,
    max_iterations: int = MAX_ITERATIONS,
) -> Intercept[Plan] | None:
    """Iterate plan -> arrival time -> goal at that time. `plan_to(goal)` returns (plan, seconds from start_s to
    the moment the hand is at the goal), or None when the planner refuses (then the intercept is None).

    Not converged after the cap still returns the last plan (to the last goal), flagged `converged=False`."""
    if max_iterations < 1:
        raise ValueError("max_iterations must be >= 1")
    first_goal = goal_at(start_s)
    goal = first_goal
    durations: list[float] = []
    plan = None
    converged = False
    for _ in range(max_iterations):
        result = plan_to(goal)
        if result is None:
            return None
        plan, duration = result
        durations.append(float(duration))
        if len(durations) >= 2 and abs(durations[-1] - durations[-2]) < tolerance_s:
            converged = True
            break
        next_goal = goal_at(start_s + durations[-1])
        if len(durations) == 1 and _distance(next_goal, goal) < 1e-12:
            converged = True  # a static target: the first plan is already the fixed point
            break
        if len(durations) == max_iterations:
            break
        goal = next_goal
    return Intercept(goal=goal, arrival_s=start_s + durations[-1], plan=plan, durations_s=tuple(durations),
                     converged=converged, first_goal=first_goal)


def _distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


__all__ = ["Intercept", "MAX_ITERATIONS", "TOLERANCE_S", "constant_velocity", "solve_intercept"]
