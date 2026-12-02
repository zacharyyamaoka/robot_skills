"""tap_layout: where N taps land on a face. The 3x / 9x / 16x / 32x rule, a pure function others can call."""

from __future__ import annotations

from ._values import number, whole

# WHY a ratio, not zero: `half - inset` of a face exactly twice its inset wide can come out as 1e-18 instead of 0, and
# rows laid 1e-18 apart would put two taps on one spot. A side under a billionth of the other is rounding, not a width.
NO_WIDTH_RATIO = 1e-9


def tap_layout(count: int, half_u_m: float, half_v_m: float) -> list[tuple[float, float]]:
    """`count` points (u, v) inside the rectangle [-half_u, half_u] x [-half_v, half_v] (the face after its inset).

    - count == 3 on a 2-D face: a triangle (never three in a line).
    - count with a factor pair: the rows x cols grid whose shape is nearest the rectangle's (9 -> 3x3 on a square).
    - any other count (5, 7, 11 …): an even spread with exactly `count` points, not all collinear when count >= 3.
    - a rectangle with no width (half_v_m == 0): `count` points in one line. Always exactly `count` points.

    WHY one rule for every count (Zach, 2026-12-02: "touching (3x, 9x, 16x, 32x etc)"): the user picks how many, never
    where; three touches must still determine a plane, so they are never laid in a line on a face that has width.

    The rule: the taps go in rows that run along the rectangle's longer side, stacked across its shorter one; every
    row and the stack itself reach from edge to edge (the rectangle is already the face after its inset, and the
    widest spread reads a tilt best). The number of rows is the one whose shape (taps per row over rows) is nearest
    the rectangle's. A count that factors into rows x cols with both >= 2 uses only such grids (so 9 is 3 x 3 on any
    face with width, and a grid is never one line). Any other count (1, 2, 3 and the primes) is dealt to its rows as
    evenly as it goes, the fuller rows spread among the others, in at least two rows from three taps on: 3 is one
    tap on one long edge and two on the other (the largest triangle the rectangle holds), 5 is 2 + 3, 7 is 2 + 3 + 2.
    One tap is the centre; two are the ends of the long centreline.

    The points come in walking order: row by row, each row walked the opposite way to the one before (a serpentine),
    so consecutive points are neighbours and a probe that visits them in order never crosses the face twice.

    A rectangle with no width either way, or with no size at all (every point is then its centre), still gives
    exactly `count` points.

    Acceptance: tests/test_probe_surfaces_plan.py (the `tap_layout` tests)."""
    count = whole(count, "tap_layout count")
    half_u = number(half_u_m, "tap_layout half_u_m", at_least=0.0)
    half_v = number(half_v_m, "tap_layout half_v_m", at_least=0.0)
    long_is_u = half_u >= half_v
    half_along, half_across = (half_u, half_v) if long_is_u else (half_v, half_u)
    row_sizes = [count] if has_no_width(half_along, half_across) else _row_sizes(count, half_along / half_across)
    return _walk(row_sizes, half_along, half_across, long_is_u)


def grid_layout(count_u: int, count_v: int, half_u_m: float, half_v_m: float) -> list[tuple[float, float]]:
    """An explicit grid, `count_u` positions along u by `count_v` along v, edge to edge over the same rectangle and
    in the same walking order as `tap_layout` (rows along the longer side, serpentine). A rectangle with no width
    cannot hold a grid: its count_u x count_v points go in one line along it, as tap_layout's do."""
    count_u, count_v = whole(count_u, "grid_layout count_u"), whole(count_v, "grid_layout count_v")
    half_u = number(half_u_m, "grid_layout half_u_m", at_least=0.0)
    half_v = number(half_v_m, "grid_layout half_v_m", at_least=0.0)
    long_is_u = half_u >= half_v
    half_along, half_across = (half_u, half_v) if long_is_u else (half_v, half_u)
    per_row, rows = (count_u, count_v) if long_is_u else (count_v, count_u)
    row_sizes = [count_u * count_v] if has_no_width(half_along, half_across) else [per_row] * rows
    return _walk(row_sizes, half_along, half_across, long_is_u)


def has_no_width(half_long_m: float, half_short_m: float) -> bool:
    """Is the rectangle a line (or a point): its shorter side nothing beside its longer one?"""
    return half_short_m <= NO_WIDTH_RATIO * half_long_m


def spread(half_m: float, count: int) -> list[float]:
    """`count` positions spread evenly over [-half, half], edge to edge and mirror-symmetric; one is the middle."""
    if count == 1:
        return [0.0]
    # the fraction first: the ends land on +-half exactly, and position i is exactly minus position count - 1 - i
    # (+ 0.0: a rectangle of no size gives 0.0, not -0.0)
    return [half_m * ((2 * index - (count - 1)) / (count - 1)) + 0.0 for index in range(count)]


def _row_sizes(count: int, aspect: float) -> list[int]:
    """How many taps go in each row, for `count` taps on a rectangle `aspect` (>= 1) times longer than it is wide."""
    grids = [rows for rows in range(2, count // 2 + 1) if count % rows == 0]     # rows x cols, both >= 2
    fewest = 1 if count < 3 else 2          # from three taps on, never one line
    choices = grids or range(fewest, max(fewest, count // 2) + 1)     # no grid: rows of at least two taps

    def mismatch(rows: int) -> float:
        """How far the layout's shape, (count / rows) taps per row over `rows` rows, is from the rectangle's: the
        ratio of the two, >= 1. Written with the products so two equally good grids (6 on a square: 3 x 2 and 2 x 3)
        tie exactly; the tie goes to the fewer, longer rows."""
        return max(count, rows * rows * aspect) / min(count, rows * rows * aspect)

    rows = min(choices, key=lambda candidate: (mismatch(candidate), candidate))
    per_row, extra = divmod(count, rows)
    # the `extra` rows that hold one more tap, spread evenly among the rows (the middle one of three, the outer two
    # of three, every other one of four), in whole numbers so the same count always gives the same rows
    fuller = {((2 * nth + 1) * rows) // (2 * extra) for nth in range(extra)}
    return [per_row + 1 if row in fuller else per_row for row in range(rows)]


def _walk(row_sizes: list[int], half_along_m: float, half_across_m: float, long_is_u: bool,
          ) -> list[tuple[float, float]]:
    """The points of rows holding `row_sizes` taps, as (u, v), row by row, every other row walked backwards."""
    walk: list[tuple[float, float]] = []
    for index, (across, size) in enumerate(zip(spread(half_across_m, len(row_sizes)), row_sizes, strict=True)):
        row = [(along, across) for along in spread(half_along_m, size)]
        walk.extend(row if index % 2 == 0 else reversed(row))
    return walk if long_is_u else [(across, along) for along, across in walk]


__all__ = ["tap_layout"]
