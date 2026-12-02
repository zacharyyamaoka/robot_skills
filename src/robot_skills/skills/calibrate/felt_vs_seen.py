"""Felt vs seen: the belt the arm FEELS (touch points) against the belt the camera SEES (depth points or a plane), in mm.

Two comparisons, both signed felt minus seen (+ = the arm felt the surface ABOVE where the camera sees it):

- **point by point** (the more direct one): for each touch, the seen surface at that spot - a robust local plane of the
  seen points within ``radius_m`` of the touch's xy - and the touch's distance from it along that plane's normal;
- **model vs model** (one step removed: both sides are fitted first): the plane through the touches against every seen
  point (or a grid of xy), the dental-scan "deviation map".

WHY both (Zach, 2026-12-02 daily note): "the mesh comparison is like 1 step removed: you first use the points to fit the
model and now we compare the models.. still useful, but also the point by point comparison is good as well."

numpy only, plain data in and out (no camera, no twin): the caller places both sides in the arm's base frame first,
the seen points through the camera pose they were taken with. The CheckHandEye leaf imports this lazily.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

# a local plane needs this many seen points inside radius_m, else the spot falls back to the seen plane
MIN_LOCAL_POINTS = 10
# robust refit: drop seen points further than max(MAD_K * 1.4826 * MAD, FLOOR) from the plane, this many times
MAD_K = 3.0
INLIER_FLOOR_M = 0.0005
REFITS = 3
LMEDS_TRIALS = 64


@dataclass(frozen=True)
class FeltPoint:
    """One confirmed touch, base frame."""

    name: str
    xyz_base_m: tuple[float, float, float]
    stamp: float  # unix s


@dataclass(frozen=True)
class SeenSurface:
    """What the camera saw, base frame (through the camera pose it was taken with)."""

    points_base_m: "np.ndarray | None"  # (M,3) depth points on the belt (robot/items masked out), or None
    plane: "tuple[tuple[float, float, float], tuple[float, float, float]] | None"  # (point, unit normal up), used when no points
    camera_pose_stamp: str  # which camera pose placed it
    source: str  # file(s)


def _up(normal: np.ndarray) -> np.ndarray:
    normal = normal / np.linalg.norm(normal)
    return normal if normal[2] >= 0 else -normal


def _plane_fit(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Least-squares plane (centroid, unit normal up, second singular value ratio); None when the points span no plane."""
    centre = points.mean(axis=0)
    _, s, vt = np.linalg.svd(points - centre, full_matrices=False)
    if len(s) < 3 or s[0] <= 0 or s[1] / s[0] < 1e-3:  # collinear (or a single point): no plane
        return None
    return centre, _up(vt[2]), float(s[1] / s[0])


def _lmeds_start(points: np.ndarray, trials: int = LMEDS_TRIALS) -> np.ndarray:
    """The points near the least-median-of-squares plane of ``trials`` seeded triples (Rousseeuw 1984): a start that
    survives up to half the patch being an item or the claw, which a least-squares start does not."""
    rng = np.random.default_rng(0)  # WHY seeded: the same cloud gives the same answer every run
    best, best_median = None, np.inf
    for _ in range(trials):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        size = np.linalg.norm(normal)
        if size < 1e-12:
            continue
        residual = np.abs((points - a) @ (normal / size))
        median = float(np.median(residual))
        if median < best_median:
            best, best_median = residual, median
    if best is None:
        return points
    return points[best <= max(MAD_K * 1.4826 * best_median, INLIER_FLOOR_M)]


def _robust_plane(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, int] | None:
    """Plane through ``points``: a least-median start, then a least-squares fit refitted REFITS times on the points
    within max(3 MAD, 0.5 mm) of it. WHY robust: an item or a mixed pixel at the claw's edge inside the 15 mm patch would
    otherwise tilt it."""
    keep = _lmeds_start(points) if len(points) > 3 else points
    if len(keep) < 3:
        keep = points
    fit = _plane_fit(keep)
    if fit is None:
        return None
    for _ in range(REFITS):
        centre, normal, _ = fit
        distance = np.abs((points - centre) @ normal)
        limit = max(MAD_K * 1.4826 * float(np.median(np.abs(distance - np.median(distance)))), INLIER_FLOOR_M)
        inliers = points[distance <= limit]
        if len(inliers) < MIN_LOCAL_POINTS or len(inliers) == len(keep):
            break
        refit = _plane_fit(inliers)
        if refit is None:
            break
        keep, fit = inliers, refit
    return fit[0], fit[1], len(keep)


class _XYIndex:
    """The seen points binned on an xy grid of cell ``radius``: a disc query reads its 3 x 3 cells only (numpy, no scipy)."""

    def __init__(self, points: np.ndarray, radius: float) -> None:
        self.points, self.radius = points, radius
        cells = np.floor(points[:, :2] / radius).astype(np.int64)
        self.order = np.lexsort((cells[:, 1], cells[:, 0]))
        keys = cells[self.order]
        self.keys, self.starts = np.unique(keys, axis=0, return_index=True)
        self.ends = np.append(self.starts[1:], len(keys))
        self.lookup = {(int(k[0]), int(k[1])): i for i, k in enumerate(self.keys)}

    def disc(self, xy: np.ndarray) -> np.ndarray:
        cx, cy = (int(v) for v in np.floor(np.asarray(xy, float) / self.radius))
        picks = [self.order[self.starts[i]:self.ends[i]]
                 for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (i := self.lookup.get((cx + dx, cy + dy))) is not None]
        if not picks:
            return self.points[:0]
        near = self.points[np.concatenate(picks)]
        return near[np.sum((near[:, :2] - xy) ** 2, axis=1) <= self.radius ** 2]


def _seen_plane(seen: SeenSurface, points: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """The seen surface as one plane: ``seen.plane`` when given, else a robust fit of every seen point."""
    if seen.plane is not None:
        return np.asarray(seen.plane[0], float), _up(np.asarray(seen.plane[1], float))
    fit = _robust_plane(points) if points is not None and len(points) >= 3 else None
    if fit is None:
        raise ValueError("the seen surface has neither a plane nor enough points to fit one")
    return fit[0], fit[1]


def _z_on(point: np.ndarray, normal: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """z of the plane (point, normal) above each xy (vertical intersection)."""
    xy = np.atleast_2d(xy)
    return point[2] - (normal[0] * (xy[:, 0] - point[0]) + normal[1] * (xy[:, 1] - point[1])) / normal[2]


def compare_felt_seen(felt: Sequence[FeltPoint], seen: SeenSurface, *, tolerance_mm: float = 1.0,
                      radius_m: float = 0.015, grid_xy_m: "np.ndarray | None" = None) -> dict:
    """Point by point: for each felt point, the seen surface at that spot (robust local plane of seen points within
    radius_m of its xy, else the seen plane), felt minus seen along the seen normal, mm (+ = felt above seen).
    Model vs model: the felt plane (>= 3 non-collinear points, else None) against every seen point (or grid_xy_m),
    signed deviation mm. Returns plain JSON data:
    {"points": [{"name","xyz_base_m","seen_xyz_base_m","felt_minus_seen_mm","within": bool,"n_seen": int}],
     "felt_plane": {"point","normal","n","rms_mm"} | None,
     "map": {"xy_m": [[x,y],...], "deviation_mm": [...]} | None,
     "summary": {"n_points","within","median_mm","worst_mm","tolerance_mm","map_within_frac" | None}}"""

    points = None
    if seen.points_base_m is not None:
        points = np.asarray(seen.points_base_m, float).reshape(-1, 3)
        points = points[np.isfinite(points).all(axis=1)]
    index = _XYIndex(points, radius_m) if points is not None and len(points) else None
    fallback: tuple[np.ndarray, np.ndarray] | None = None

    def seen_at(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
        """(a point of the seen surface at xy, its unit normal up, how many seen points placed it: 0 = the seen plane)."""
        nonlocal fallback
        if index is not None:
            near = index.disc(xy)
            if len(near) >= MIN_LOCAL_POINTS:
                fit = _robust_plane(near)
                if fit is not None:
                    return fit[0], fit[1], fit[2]
        if fallback is None:
            fallback = _seen_plane(seen, points)
        return fallback[0], fallback[1], 0

    rows = []
    for touch in felt:
        p = np.asarray(touch.xyz_base_m, float)
        centre, normal, n_seen = seen_at(p[:2])
        d = float((p - centre) @ normal)  # felt minus seen along the seen normal
        foot = p - d * normal
        rows.append({"name": touch.name, "xyz_base_m": [float(v) for v in p], "seen_xyz_base_m": [float(v) for v in foot],
                     "felt_minus_seen_mm": 1e3 * d, "within": bool(abs(1e3 * d) <= tolerance_mm), "n_seen": int(n_seen)})

    felt_plane = None
    map_out = None
    felt_xyz = np.array([t.xyz_base_m for t in felt], float).reshape(-1, 3)
    fit = _plane_fit(felt_xyz) if len(felt_xyz) >= 3 else None
    if fit is not None:
        f_point, f_normal, _ = fit
        rms = float(np.sqrt(np.mean(((felt_xyz - f_point) @ f_normal) ** 2)))
        felt_plane = {"point": [float(v) for v in f_point], "normal": [float(v) for v in f_normal], "n": len(felt_xyz),
                      "rms_mm": 1e3 * rms}
        if grid_xy_m is not None:
            grid = np.asarray(grid_xy_m, float).reshape(-1, 2)
            deviation = []
            for xy in grid:
                centre, normal, _ = seen_at(xy)
                seen_xyz = np.array([xy[0], xy[1], _z_on(centre, normal, xy)[0]])
                deviation.append(-1e3 * float((seen_xyz - f_point) @ f_normal))  # felt plane minus seen, + = felt above
            map_out = {"xy_m": grid.tolist(), "deviation_mm": deviation}
        elif points is not None and len(points):
            deviation = -1e3 * ((points - f_point) @ f_normal)
            map_out = {"xy_m": points[:, :2].tolist(), "deviation_mm": deviation.tolist()}

    values = np.array([r["felt_minus_seen_mm"] for r in rows], float)
    map_within = None
    if map_out is not None and map_out["deviation_mm"]:
        map_within = float(np.mean(np.abs(np.asarray(map_out["deviation_mm"])) <= tolerance_mm))
    summary = {
        "n_points": len(rows),
        "within": int(sum(r["within"] for r in rows)),
        "median_mm": float(np.median(values)) if len(values) else None,
        "worst_mm": float(values[np.argmax(np.abs(values))]) if len(values) else None,
        "tolerance_mm": float(tolerance_mm),
        "map_within_frac": map_within,
    }
    return {"points": rows, "felt_plane": felt_plane, "map": map_out, "summary": summary}


__all__ = ["FeltPoint", "SeenSurface", "compare_felt_seen"]
