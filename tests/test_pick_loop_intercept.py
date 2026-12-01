"""The moving-goal intercept (pick_loop.intercept): the fixed point on arrival time against the analytic intercept
of a constant-speed arm and a constant-velocity target."""

from __future__ import annotations

import math

import numpy as np
import pytest

from robot_skills.pick_loop.intercept import constant_velocity, solve_intercept

START = np.array([0.0, -0.4, 0.3])  # where the arm starts
ARM_SPEED = 1.0  # m/s, straight line
OVERHEAD_S = 0.25  # a fixed part of every plan (e.g. the descend), independent of the goal


def arm(overhead_s: float = 0.0):
    calls = []

    def plan_to(goal):
        calls.append(goal)
        duration = float(np.linalg.norm(np.asarray(goal) - START)) / ARM_SPEED + overhead_s
        return ("plan", tuple(goal)), duration

    return plan_to, calls


def analytic(p0, velocity, seen_s, start_s, overhead_s=0.0):
    """Smallest T >= overhead with |p0 + v (start_s + T - seen_s) - START| = c (T - overhead)."""
    p0, v = np.asarray(p0, float), np.asarray(velocity, float)
    r = p0 + v * (start_s + overhead_s - seen_s) - START  # target at the first instant motion could end, minus start
    # |r + v u| = c u, u = T - overhead
    a = v @ v - ARM_SPEED**2
    b = 2.0 * (r @ v)
    c = r @ r
    roots = np.roots([a, b, c])
    u = min(float(x.real) for x in roots if abs(x.imag) < 1e-12 and x.real >= 0.0)
    return overhead_s + u


@pytest.mark.parametrize("overhead_s", [0.0, OVERHEAD_S])
@pytest.mark.parametrize("velocity", [(0.2, 0.0, 0.0), (-0.15, 0.1, 0.0), (0.0, -0.25, 0.0)])
def test_constant_velocity_target_converges_to_the_analytic_intercept(velocity, overhead_s):
    p0, seen_s, start_s = (0.3, 0.2, 0.05), 1.0, 1.4
    plan_to, calls = arm(overhead_s)
    result = solve_intercept(plan_to, constant_velocity(p0, velocity, seen_s), start_s)
    assert result is not None and result.converged
    assert result.iterations <= 5 and len(calls) == result.iterations
    expected = analytic(p0, velocity, seen_s, start_s, overhead_s)
    assert result.arrival_s - start_s == pytest.approx(expected, abs=2e-3)
    # The goal is the target where it is when the hand gets there, and the plan aims at it.
    assert np.allclose(result.goal, constant_velocity(p0, velocity, seen_s)(result.arrival_s), atol=1e-3)
    assert result.plan == ("plan", tuple(result.goal))
    # The end point moved: from where the target was at start_s, by the target's travel during the plan.
    speed = float(np.linalg.norm(velocity))
    assert result.goal_shift_m == pytest.approx(speed * (result.durations_s[-2]), abs=1e-9)


def test_iteration_contracts_geometrically_at_target_over_arm_speed():
    plan_to, _ = arm()
    result = solve_intercept(plan_to, constant_velocity((0.3, 0.2, 0.05), (0.2, 0.0, 0.0), 0.0), 0.0,
                             tolerance_s=1e-9, max_iterations=5)
    steps = np.abs(np.diff(result.durations_s))
    ratios = steps[1:] / steps[:-1]
    assert np.all(ratios < 0.2 + 0.02), ratios  # |v| / c = 0.2


def test_static_target_is_one_plan():
    plan_to, calls = arm()
    result = solve_intercept(plan_to, constant_velocity((0.3, 0.2, 0.05), (0.0, 0.0, 0.0), 0.0), 2.0)
    assert result.converged and result.iterations == 1 and len(calls) == 1
    assert result.goal == result.first_goal and result.goal_shift_m == 0.0


def test_target_almost_as_fast_as_the_arm_stops_at_the_cap_and_says_so():
    plan_to, calls = arm()
    result = solve_intercept(plan_to, constant_velocity((0.3, 0.2, 0.05), (0.95, 0.0, 0.0), 0.0), 0.0)
    assert not result.converged
    assert result.iterations == 5 and len(calls) == 5
    assert result.plan == ("plan", tuple(result.goal))  # the last plan still matches the last goal


def test_a_refused_plan_is_no_intercept():
    def plan_to(goal):
        return None if goal[0] > 0.35 else (("plan", goal), 0.5)

    assert solve_intercept(plan_to, constant_velocity((0.3, 0.2, 0.05), (0.2, 0.0, 0.0), 0.0), 0.0) is None


def test_cap_must_allow_one_plan():
    plan_to, _ = arm()
    with pytest.raises(ValueError):
        solve_intercept(plan_to, constant_velocity((0, 0, 0), (0, 0, 0), 0.0), 0.0, max_iterations=0)


def test_analytic_helper_is_right():
    # Sanity on the ruler: a target moving straight away from the arm along x at v from distance d: T = d / (c - v).
    p0 = START + np.array([0.5, 0.0, 0.0])
    assert analytic(p0, (0.2, 0.0, 0.0), 0.0, 0.0) == pytest.approx(0.5 / 0.8)
    assert math.isfinite(analytic(p0, (-0.2, 0.0, 0.0), 0.0, 0.0))


def test_intercept_module_is_pure():
    import inspect

    import robot_skills.pick_loop.intercept as intercept
    from purity import names_in

    source = inspect.getsource(intercept)
    assert names_in(source) == ([], [])
    assert "import numpy" not in source and "robot_msgs" not in source.split('"""', 2)[2]
