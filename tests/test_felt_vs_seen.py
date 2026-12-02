"""felt_vs_seen: the belt the arm feels against the belt the camera sees, point by point and plane vs map.

A seen belt is a known tilted plane sampled like a depth camera (a regular xy grid); the felt points sit a known height
off it. The comparison must give that height back exactly, stay within the noise when the seen points are noisy and
carry stray item pixels, refuse a felt plane from fewer than three (or collinear) touches, and its gate must FAIL when
the felt belt is 2 mm off the seen one.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from robot_skills.skills.calibrate.felt_vs_seen import FeltPoint, SeenSurface, compare_felt_seen

# a belt 0.68 m under the base, tilted 1.3 deg about one axis and 0.6 deg about the other (today's real belt is ~1.3 deg)
SLOPE_X, SLOPE_Y, HEIGHT = np.tan(np.radians(1.3)), np.tan(np.radians(-0.6)), -0.68
TOUCH_XY = ((-0.242, -0.0125), (-0.424, -0.046), (-0.243, -0.0467), (-0.33, 0.02))


def belt_z(x, y):
    return HEIGHT + SLOPE_X * (np.asarray(x) + 0.3) + SLOPE_Y * np.asarray(y)


def belt_normal() -> np.ndarray:
    n = np.array([-SLOPE_X, -SLOPE_Y, 1.0])
    return n / np.linalg.norm(n)


def seen_cloud(noise_m: float = 0.0, seed: int = 0) -> np.ndarray:
    xs, ys = np.meshgrid(np.arange(-0.50, -0.15, 0.0015), np.arange(-0.10, 0.08, 0.0015))
    x, y = xs.ravel(), ys.ravel()
    z = belt_z(x, y) + np.random.default_rng(seed).normal(0.0, noise_m, x.size)
    return np.column_stack([x, y, z])


def touches(offset_m: float, xy=TOUCH_XY) -> list[FeltPoint]:
    """Touches ``offset_m`` above the seen belt ALONG ITS NORMAL (the quantity the comparison reports)."""
    n = belt_normal()
    out = []
    for i, (x, y) in enumerate(xy):
        on_belt = np.array([x, y, belt_z(x, y)])
        out.append(FeltPoint(f"t{i}", tuple(float(v) for v in on_belt + offset_m * n), 1_764_700_000.0 + i))
    return out


def seen(points=None, plane=None) -> SeenSurface:
    return SeenSurface(points, plane, "2026-12-01T20:53:10Z", "synthetic")


def gate(result: dict) -> bool:
    """The hand-eye height gate the CheckHandEye leaf applies: every touch within tolerance of the seen belt."""
    s = result["summary"]
    return s["n_points"] > 0 and s["within"] == s["n_points"]


def test_known_tilted_plane_and_offset_recover_exactly():
    result = compare_felt_seen(touches(-0.0017), seen(seen_cloud()))
    for row in result["points"]:
        assert row["felt_minus_seen_mm"] == pytest.approx(-1.7, abs=1e-6)
        assert row["n_seen"] >= 300  # a 15 mm disc on a 1.5 mm grid
        assert row["within"] is False
        felt, foot = np.array(row["xyz_base_m"]), np.array(row["seen_xyz_base_m"])
        assert foot[2] == pytest.approx(belt_z(*foot[:2]), abs=1e-9)  # the foot is ON the seen belt
        assert np.cross(felt - foot, belt_normal()) == pytest.approx(np.zeros(3), abs=1e-9)  # along its normal
    plane = result["felt_plane"]
    assert plane["n"] == 4 and plane["rms_mm"] == pytest.approx(0.0, abs=1e-6)
    assert np.dot(plane["normal"], belt_normal()) == pytest.approx(1.0, abs=1e-12)
    deviation = np.asarray(result["map"]["deviation_mm"])
    assert len(deviation) == len(seen_cloud())
    assert deviation == pytest.approx(np.full(len(deviation), -1.7), abs=1e-6)
    s = result["summary"]
    assert (s["n_points"], s["within"], s["tolerance_mm"], s["map_within_frac"]) == (4, 0, 1.0, 0.0)
    assert s["median_mm"] == pytest.approx(-1.7, abs=1e-6) and s["worst_mm"] == pytest.approx(-1.7, abs=1e-6)
    json.dumps(result)  # plain JSON data


def test_plane_only_seen_surface_and_grid_map():
    """No seen points: the seen plane places every touch (n_seen 0), and a grid map reads it too."""
    n = belt_normal()
    point = (-0.3, 0.0, float(belt_z(-0.3, 0.0)))
    grid = np.array([[-0.45, -0.05], [-0.3, 0.0], [-0.2, 0.05]])
    result = compare_felt_seen(touches(0.0004), seen(None, (point, tuple(-n))), grid_xy_m=grid)  # a normal given DOWN is flipped up
    assert [r["n_seen"] for r in result["points"]] == [0, 0, 0, 0]
    assert [r["felt_minus_seen_mm"] for r in result["points"]] == pytest.approx([0.4] * 4, abs=1e-6)
    assert all(r["within"] for r in result["points"]) and gate(result)
    assert result["map"]["xy_m"] == grid.tolist()
    assert result["map"]["deviation_mm"] == pytest.approx([0.4] * 3, abs=1e-6)


def test_noise_and_item_pixels_stay_inside_the_noise():
    """1 mm depth noise and an item standing 25 mm proud right beside a touch: the local robust plane still reads the
    belt's offset to well under the tolerance."""
    cloud = seen_cloud(noise_m=0.001, seed=3)
    x0, y0 = TOUCH_XY[0]
    item = np.sum((cloud[:, :2] - (x0 + 0.008, y0)) ** 2, axis=1) < 0.006 ** 2
    cloud[item, 2] += 0.025
    result = compare_felt_seen(touches(0.0005), seen(cloud))
    for row in result["points"]:
        assert row["felt_minus_seen_mm"] == pytest.approx(0.5, abs=0.25)
    assert gate(result)
    assert result["summary"]["map_within_frac"] > 0.6  # 1 mm sigma noise around +0.5: most points inside +-1 mm


def test_fewer_than_three_or_collinear_touches_give_no_felt_plane():
    cloud = seen_cloud()
    two = compare_felt_seen(touches(0.0, TOUCH_XY[:2]), seen(cloud))
    assert two["felt_plane"] is None and two["map"] is None and two["summary"]["map_within_frac"] is None
    assert len(two["points"]) == 2  # the point-by-point comparison still runs
    line = compare_felt_seen(touches(0.0, ((-0.4, -0.02), (-0.3, -0.02), (-0.2, -0.02))), seen(cloud))
    assert line["felt_plane"] is None
    none = compare_felt_seen([], seen(cloud))
    assert none["points"] == [] and none["summary"]["median_mm"] is None and not gate(none)


def test_a_touch_off_the_seen_points_falls_back_to_the_seen_plane():
    cloud = seen_cloud()
    far = touches(0.0, ((-0.9, 0.5),))  # 0.4 m from any seen point
    point = (-0.3, 0.0, float(belt_z(-0.3, 0.0)))
    row = compare_felt_seen(far, seen(cloud, (point, tuple(belt_normal()))))["points"][0]
    assert row["n_seen"] == 0 and row["felt_minus_seen_mm"] == pytest.approx(0.0, abs=1e-6)
    row = compare_felt_seen(far, seen(cloud))["points"][0]  # no plane given: a robust fit of every seen point
    assert row["n_seen"] == 0 and row["felt_minus_seen_mm"] == pytest.approx(0.0, abs=1e-6)
    with pytest.raises(ValueError):
        compare_felt_seen(far, seen(None, None))


@pytest.mark.parametrize("offset_mm, passes", [(0.0, True), (0.9, True), (2.0, False), (-2.0, False)])
def test_the_gate_fails_on_a_2_mm_offset(offset_mm, passes):
    """The ruler goes red: a felt belt 2 mm above or below the seen one fails the 1 mm gate, 0 and 0.9 mm pass."""
    result = compare_felt_seen(touches(offset_mm / 1e3), seen(seen_cloud(noise_m=0.0003, seed=5)))
    assert gate(result) is passes
    assert result["summary"]["median_mm"] == pytest.approx(offset_mm, abs=0.1)
