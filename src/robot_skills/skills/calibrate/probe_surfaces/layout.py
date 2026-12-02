"""tap_layout: where N taps land on a face. The 3x / 9x / 16x / 32x rule, a pure function others can call."""

from __future__ import annotations


def tap_layout(count: int, half_u_m: float, half_v_m: float) -> list[tuple[float, float]]:
    """`count` points (u, v) inside the rectangle [-half_u, half_u] x [-half_v, half_v] (the face after its inset).

    - count == 3 on a 2-D face: a triangle (never three in a line).
    - count with a factor pair: the rows x cols grid whose shape is nearest the rectangle's (9 -> 3x3 on a square).
    - any other count (5, 7, 11 …): an even spread with exactly `count` points, not all collinear when count >= 3.
    - a rectangle with no width (half_v_m == 0): `count` points in one line. Always exactly `count` points.

    WHY one rule for every count (Zach, 2026-12-02: "touching (3x, 9x, 16x, 32x etc)"): the user picks how many, never
    where; three touches must still determine a plane, so they are never laid in a line on a face that has width.

    Where the rule leaves room, the acceptance tests hold it to this: a factor pair has rows and cols both >= 2 (so 9
    is 3 x 3 on any face with width, and a grid is never one line); one tap is the centre; the taps are spread (no two
    closer than half the even spacing sqrt(area / count)). Whether a grid reaches the rectangle's edge or sits at
    cell centres is the implementer's choice.

    Acceptance: tests/test_probe_surfaces_plan.py (the `tap_layout` tests)."""
    raise NotImplementedError("planner: tap_layout — count points evenly over the [-half_u, half_u] x [-half_v, half_v] rectangle")


__all__ = ["tap_layout"]
